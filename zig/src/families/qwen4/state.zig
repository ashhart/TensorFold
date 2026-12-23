//! One stream owns its KV prefix and recurrent frames; queue-ordered copies commit exactly the accepted row.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
pub fn State(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const CommitMode = enum { full_or_zero, arbitrary_prefix };
        pub const View = struct { buffer: B.Buffer, offset: usize, len: usize };
        pub const RecurrentCommit = struct { generation: u64, accepted_rows: usize, candidate_slot: usize };
        pub const metric_window_limit = @import("frame_rotation_metrics.zig").metric_window_limit;
        pub const RotationCopy = @import("frame_rotation_metrics.zig").RotationCopy;
        pub const RotationMetrics = @import("frame_rotation_metrics.zig").RotationMetrics;
        pub const VisionSpan = struct { at: u32, n: u32, row: u32 };
        pub const Vision = struct {
            rows: B.Buffer,
            spans: []const VisionSpan,
            pos3: []const i32,
            frame_end: u32,
            delta: i32,
            pub fn atPos(v: *const Vision, pos: usize) [3]i32 {
                return if (pos < v.frame_end) v.pos3[pos * 3 ..][0..3].* else @splat(@as(i32, @intCast(pos)) + v.delta);
            }
        };
        const BaseFlags = packed struct(u8) { valid: bool = false, in_place: bool = false, parity: u1 = 0, _pad: u5 = 0 };
        /// Split replay bookkeeping lives off the default resident State and is created only for opt-in rotation.
        pub const FrameRotationState = struct {
            recurrent_frames: ?B.Buffer = null,
            rollback_projections: ?B.Buffer = null,
            trace_recurrent: ?B.Buffer = null,
            trace_stride: usize = 0,
            recurrent_current_slot: usize = 0,
            recurrent_bytes: usize = 0,
            rollback_window: usize = 0,
            rotated: bool = false,
            allocated_device_bytes: u64 = 0,
            reserved_device_bytes: u64 = 0,
            diagnostic_device_bytes: u64 = 0,
            diagnostic_host_bytes: u64 = 0,
            trace_rows: usize = 0,
            generation: u64 = 0,
            recurrent_commit: ?RecurrentCommit = null,
            projection_generation: [cfg.max_layers]u64 = @splat(0),
            projection_valid_rows: [cfg.max_layers]usize = @splat(0),
            vision: ?Vision = null,
            metrics: ?*RotationMetrics = null,
        };
        const VisionStorage = union(enum) { none, payload: Vision, frame_rotation: *FrameRotationState };
        const Phase = enum { empty, ready, working, working_full_or_zero, verified, verified_full_or_zero, poisoned, released };
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        layout: layout_.Layout,
        buffer: B.Buffer,
        tokens: []u32,
        window: usize,
        bytes: usize,
        pos: usize = 0,
        base_pos: usize = 0,
        rows: usize = 0,
        phase: Phase = .empty,
        base_flags: BaseFlags = .{},
        last_only_run: bool = false,
        vision: VisionStorage = .none,
        recorded: [cfg.max_layers]bool = @splat(false),
        pub fn frameRotation(s: *const Self) ?*FrameRotationState {
            return switch (s.vision) {
                .frame_rotation => |r| r,
                else => null,
            };
        }
        pub fn hasFrameRotation(s: *const Self) bool {
            return if (s.frameRotation()) |r| r.rotated else false;
        }
        pub fn visionValue(s: *const Self) ?Vision {
            return switch (s.vision) {
                .none => null,
                .payload => |v| v,
                .frame_rotation => |r| r.vision,
            };
        }
        pub fn visionMut(s: *Self) ?*Vision {
            return switch (s.vision) {
                .none => null,
                .payload => |*v| v,
                .frame_rotation => |r| if (r.vision) |*v| v else null,
            };
        }
        pub fn setVision(s: *Self, value: ?Vision) void {
            if (s.frameRotation()) |r| {
                r.vision = value;
            } else if (value) |v| {
                s.vision = .{ .payload = v };
            } else {
                s.vision = .none;
            }
        }
        pub fn rotationMetrics(s: *const Self) RotationMetrics {
            const r = s.frameRotation() orelse return .{};
            return if (r.metrics) |metrics| metrics.* else .{};
        }
        /// Allocation alone queues no writes; reset initializes the frame after ownership has transferred.
        pub fn openWithLayout(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, layout: layout_.Layout, window: usize, budget: u64, metrics_enabled: bool) !Self {
            if (layout.capacity == 0 or layout.capacity > c.context or layout.count == 0 or layout.count > cfg.max_layers) return error.Qwen4StateCapacity;
            _ = try layout.deviceBytes(window);
            const n = try layout.frameBytes(window);
            const reserved_n = try B.allocationBytes(n);
            if (reserved_n > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, layout.capacity);
            errdefer a.free(tokens);
            const buffer = try backend.allocate(n);
            errdefer backend.release(buffer);
            var state: Self = .{
                .a = a,
                .backend = backend,
                .c = c,
                .layout = layout,
                .buffer = buffer,
                .tokens = tokens,
                .window = window,
                .bytes = n,
            };
            if (metrics_enabled) try state.attachFrameRotation(.{
                .recurrent_bytes = 0,
                .rollback_window = 0,
                .rotated = false,
                .allocated_device_bytes = reserved_n,
                .reserved_device_bytes = reserved_n,
            }, true);
            @import("frame_rotation_metrics.zig").noteStorage(B, &state);
            return state;
        }
        /// Open the default resident layout while keeping opt-in replay metadata off the State object.
        pub fn openWithRotation(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, layout: layout_.Layout, window: usize, rollback_window: usize, budget: u64, metrics_enabled: bool) !Self {
            if (layout.capacity == 0 or layout.capacity > c.context or layout.count == 0 or layout.count > cfg.max_layers) return error.Qwen4StateCapacity;
            if (rollback_window > window) return error.Qwen4Window;
            _ = try layout.rotatedDeviceBytes(c, window, rollback_window);
            const n = try layout.frameBytes(window);
            const recurrent_bytes = try layout.recurrentPayloadBytes();
            const recurrent_n = try std.math.mul(usize, 2, recurrent_bytes);
            const projection_n = try layout.gdnProjectionBytes(c, window, rollback_window);
            var reserved_n: u64 = try B.allocationBytes(n);
            if (recurrent_n != 0) reserved_n = try std.math.add(u64, reserved_n, try B.allocationBytes(recurrent_n));
            if (projection_n != 0) reserved_n = try std.math.add(u64, reserved_n, try B.allocationBytes(projection_n));
            if (reserved_n > budget) return error.Qwen4StateBudget;
            var allocated_n: u64 = try B.allocationBytes(n);
            if (recurrent_n != 0) allocated_n = try std.math.add(u64, allocated_n, try B.allocationBytes(recurrent_n));
            const tokens = try a.alloc(u32, layout.capacity);
            errdefer a.free(tokens);
            const buffer = try backend.allocate(n);
            errdefer backend.release(buffer);
            const recurrent_frames: ?B.Buffer = if (recurrent_n != 0) try backend.allocate(recurrent_n) else null;
            errdefer if (recurrent_frames) |frames| backend.release(frames);
            var state: Self = .{
                .a = a,
                .backend = backend,
                .c = c,
                .layout = layout,
                .buffer = buffer,
                .tokens = tokens,
                .window = window,
                .bytes = n,
            };
            try state.attachFrameRotation(.{
                .recurrent_frames = recurrent_frames,
                .recurrent_bytes = recurrent_bytes,
                .rollback_window = rollback_window,
                .rotated = true,
                .allocated_device_bytes = allocated_n,
                .reserved_device_bytes = reserved_n,
            }, metrics_enabled);
            @import("frame_rotation_metrics.zig").noteStorage(B, &state);
            return state;
        }
        fn attachFrameRotation(s: *Self, initial: FrameRotationState, metrics_enabled: bool) !void {
            const owner = try s.a.create(FrameRotationState);
            errdefer s.a.destroy(owner);
            owner.* = initial;
            if (metrics_enabled) {
                const metrics = try s.a.create(RotationMetrics);
                errdefer s.a.destroy(metrics);
                metrics.* = .{};
                owner.metrics = metrics;
                owner.diagnostic_host_bytes = @sizeOf(RotationMetrics);
            }
            s.vision = .{ .frame_rotation = owner };
        }
        pub fn open(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64) !Self {
            return openWithLayout(a, backend, c, try layout_.Layout.of(c, capacity), window, budget, false);
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        /// The engine may drain all its slots once; a failed drain must retain every slot instead.
        pub fn deinitDrained(s: *Self) void {
            s.releaseIdleDrained();
            if (s.frameRotation()) |r| {
                if (r.metrics) |metrics| s.a.destroy(metrics);
                s.a.destroy(r);
            }
            s.* = undefined;
        }
        pub fn releaseIdleDrained(s: *Self) void {
            @import("state_idle.zig").release(B, s);
        }
        pub fn isReleased(s: *const Self) bool {
            return s.phase == .released;
        }
        pub fn restoreIdle(s: *Self) !void {
            try @import("state_idle.zig").restore(B, s);
        }
        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.phase = .poisoned;
        }
        pub fn reset(s: *Self) !void {
            if (s.isReleased()) return error.Qwen4StatePhase;
            s.poison();
            try s.backend.zero(s.buffer, s.layout.kv_bytes, s.bytes - s.layout.kv_bytes);
            if (s.frameRotation()) |r| {
                if (r.recurrent_frames) |frames| try s.backend.zero(frames, 0, try std.math.mul(usize, 2, r.recurrent_bytes));
                if (r.trace_recurrent) |trace| try s.backend.zero(trace, 0, try std.math.mul(usize, s.window, r.trace_stride));
                if (r.rotated) r.generation = try std.math.add(u64, r.generation, 1);
                r.recurrent_current_slot = 0;
                r.recurrent_commit = null;
                r.projection_generation = @splat(0);
                r.projection_valid_rows = @splat(0);
                r.trace_rows = 0;
            }
            s.pos = 0;
            s.base_pos = 0;
            s.rows = 0;
            s.base_flags = .{};
            s.last_only_run = false;
            s.setVision(null);
            s.phase = .ready;
        }
        pub fn clearBase(s: *Self) void {
            s.base_flags = .{};
        }
        pub fn parityBit(s: *const Self) u1 {
            return s.base_flags.parity;
        }
        pub fn currentOffset(s: *const Self) usize {
            return s.layout.kv_bytes + @as(usize, if (s.base_flags.parity == 1) 2 else 0) * s.layout.state_bytes;
        }
        pub fn layers(s: *const Self) usize {
            return s.layout.count;
        }
        /// Bytes reserved by the engine but not yet backed by an allocation.
        pub fn pendingDeviceReservation(s: *const Self) u64 {
            const r = s.frameRotation() orelse return 0;
            return r.reserved_device_bytes -| r.allocated_device_bytes;
        }
        pub fn history(s: *const Self) []const u32 {
            return s.tokens[0..s.pos];
        }
        fn frame(s: *const Self, slot: usize, range: layout_.Range) !View {
            if (slot > s.window + 1 or range.offset > s.layout.state_bytes or range.bytes > s.layout.state_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = s.layout.kv_bytes + slot * s.layout.state_bytes + range.offset, .len = range.bytes };
        }
        fn isWorking(s: *const Self) bool {
            return s.phase == .working or s.phase == .working_full_or_zero;
        }
        pub fn isVerified(s: *const Self) bool {
            return s.phase == .verified or s.phase == .verified_full_or_zero;
        }
        pub fn isFullOrZero(s: *const Self) bool {
            return s.phase == .working_full_or_zero or s.phase == .verified_full_or_zero;
        }
        fn recurrentFrame(s: *const Self, spare: bool, range: layout_.Range) !View {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            if (!r.rotated or r.recurrent_bytes == 0 or range.offset > r.recurrent_bytes or range.bytes > r.recurrent_bytes - range.offset) return error.Qwen4StateRange;
            const frames = r.recurrent_frames orelse return error.Qwen4StateRange;
            const relative_slot: usize = if (spare) 1 else 0;
            const slot = if (relative_slot == 0) r.recurrent_current_slot else 1 - r.recurrent_current_slot;
            return .{ .buffer = frames, .offset = slot * r.recurrent_bytes + range.offset, .len = range.bytes };
        }
        pub fn current(s: *const Self, range: layout_.Range) !View {
            return s.frame(if (s.base_flags.parity == 1) 2 else 0, range);
        }
        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.frame(1, range);
        }
        pub fn recurrentCurrent(s: *const Self, range: layout_.Range) !View {
            return s.recurrentFrame(false, range);
        }
        pub fn recurrentSpare(s: *const Self, range: layout_.Range) !View {
            return s.recurrentFrame(true, range);
        }
        pub fn currentRecurrent(s: *const Self) !View {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            if (!r.rotated) return error.Qwen4StateRange;
            return s.recurrentFrame(false, .{ .bytes = r.recurrent_bytes });
        }
        fn rotateRecurrent(s: *Self) void {
            if (s.frameRotation()) |r| {
                if (r.rotated and r.recurrent_bytes != 0) {
                    r.recurrent_current_slot = 1 - r.recurrent_current_slot;
                }
            }
        }
        pub fn metricsEnabled(s: *const Self) bool {
            return if (s.frameRotation()) |r| r.metrics != null else false;
        }
        pub fn noteRecurrentD2DCopy(s: *Self, bytes: usize, operation: RotationCopy) void {
            const m = if (s.frameRotation()) |r| r.metrics else null;
            if (m == null) return;
            const metrics = m.?;
            metrics.recurrent_d2d_copy_bytes +|= @intCast(bytes);
            switch (operation) {
                .begin => metrics.recurrent_copy_begin_bytes +|= @intCast(bytes),
                .commit => metrics.recurrent_copy_commit_bytes +|= @intCast(bytes),
                .abort => metrics.recurrent_copy_abort_bytes +|= @intCast(bytes),
                .snapshot_capture => metrics.recurrent_copy_snapshot_capture_bytes +|= @intCast(bytes),
                .snapshot_restore => metrics.recurrent_copy_snapshot_restore_bytes +|= @intCast(bytes),
            }
        }
        pub fn noteSnapshotCopy(s: *Self, bytes: usize, capture: bool) void {
            const m = if (s.frameRotation()) |r| r.metrics else null;
            if (m == null) return;
            const metrics = m.?;
            metrics.snapshot_copy_bytes +|= @intCast(bytes);
            if (capture) {
                metrics.snapshot_capture_bytes +|= @intCast(bytes);
            } else {
                metrics.snapshot_restore_bytes +|= @intCast(bytes);
            }
        }
        fn noteVerificationRound(s: *Self, width: usize) void {
            const m = if (s.frameRotation()) |r| r.metrics else null;
            if (m == null) return;
            const metrics = m.?;
            if (width <= metric_window_limit) {
                metrics.verification_rounds_by_width[width] +|= 1;
            } else {
                metrics.untracked_wide_windows +|= 1;
            }
        }
        fn noteAcceptedWindow(s: *Self, width: usize, accepted: usize) void {
            const m = if (s.frameRotation()) |r| r.metrics else null;
            if (m == null) return;
            const metrics = m.?;
            if (width <= metric_window_limit and accepted <= metric_window_limit)
                metrics.accepted_by_window_and_rows[width][accepted] +|= 1;
        }
        fn ensureReservedSidecar(s: *Self, bytes: usize) !B.Buffer {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            const allocation = try B.allocationBytes(bytes);
            const total = try std.math.add(u64, r.allocated_device_bytes, allocation);
            if (total > r.reserved_device_bytes) return error.Qwen4StateBudget;
            const buffer = try s.backend.allocate(bytes);
            r.allocated_device_bytes = total;
            @import("frame_rotation_metrics.zig").noteStorage(B, s);
            return buffer;
        }
        fn ensureRollbackProjections(s: *Self) !void {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            if (!r.rotated) return error.Qwen4StateRange;
            if (r.rollback_projections != null) return;
            const bytes = try s.layout.gdnProjectionBytes(s.c, s.window, r.rollback_window);
            if (bytes == 0) return;
            r.rollback_projections = try s.ensureReservedSidecar(bytes);
            // Refresh allocation metrics after the resident sidecar becomes visible.
            @import("frame_rotation_metrics.zig").noteStorage(B, s);
            if (r.metrics) |m| m.peak_rollback_projection_allocated_bytes = @max(m.peak_rollback_projection_allocated_bytes, try B.allocationBytes(bytes));
        }
        /// Diagnostic trace storage is admitted separately and can never spend the rollback reservation.
        pub fn ensureTraceRecurrent(s: *Self, rows: usize, stride: usize, diagnostic_budget: u64) !void {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            if (!r.rotated or r.recurrent_bytes == 0 or rows == 0 or rows > s.window or stride < r.recurrent_bytes or stride % 16 != 0) return error.Qwen4StateRange;
            if (r.trace_recurrent == null) {
                const bytes = try std.math.mul(usize, s.window, stride);
                const allocation = try B.allocationBytes(bytes);
                const total = try std.math.add(u64, r.diagnostic_device_bytes, allocation);
                if (total > diagnostic_budget) return error.Qwen4StateBudget;
                r.trace_recurrent = try s.backend.allocate(bytes);
                r.diagnostic_device_bytes = total;
                if (r.metrics) |m| m.diagnostic_budget_bytes = @max(m.diagnostic_budget_bytes, diagnostic_budget);
                r.trace_stride = stride;
                @import("frame_rotation_metrics.zig").noteStorage(B, s);
            } else if (stride > r.trace_stride) return error.Qwen4StateRange;
            r.trace_rows = rows;
        }
        pub fn traceRecurrentRows(s: *const Self, range: layout_.Range, rows: usize) !View {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            const buffer = r.trace_recurrent orelse return error.Qwen4StateRange;
            if (rows == 0 or rows > r.trace_rows or range.offset > r.trace_stride or range.bytes > r.trace_stride - range.offset) return error.Qwen4StateRange;
            const len = try std.math.add(usize, try std.math.mul(usize, rows - 1, r.trace_stride), range.bytes);
            return .{ .buffer = buffer, .offset = range.offset, .len = len };
        }
        pub fn traceRecurrentRow(s: *const Self, range: layout_.Range, index: usize) !View {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            if (index >= r.trace_rows or range.offset > r.trace_stride or range.bytes > r.trace_stride - range.offset) return error.Qwen4StateRange;
            var view = try s.traceRecurrentRows(range, r.trace_rows);
            view.offset += index * r.trace_stride;
            view.len = range.bytes;
            return view;
        }
        fn projectionView(s: *const Self, layer: usize, rows: usize) !View {
            const r = s.frameRotation() orelse return error.Qwen4StateRange;
            if (!r.rotated or layer >= s.layout.count or rows == 0 or rows > layout_.Layout.gdnProjectionRows(s.window, r.rollback_window)) return error.Qwen4StateRange;
            if (s.layout.layers[layer].recurrent.bytes == 0) return error.Qwen4StateRange;
            const projections = r.rollback_projections orelse return error.Qwen4StateRange;
            const offset = try s.layout.gdnProjectionOffset(s.c, s.window, r.rollback_window, layer);
            const per_row = try layout_.Layout.gdnProjectionRowBytes(s.c);
            const len = try std.math.mul(usize, per_row, rows);
            const projection_bytes = try s.layout.gdnProjectionBytes(s.c, s.window, r.rollback_window);
            if (offset > projection_bytes or len > projection_bytes - offset) return error.Qwen4StateRange;
            return .{ .buffer = projections, .offset = offset, .len = len };
        }
        /// The first `rows` packed projections for a layer are valid only in their capture generation.
        pub fn gdnProjection(s: *const Self, layer: usize, rows: usize) !View {
            const r = s.frameRotation() orelse return error.Qwen4ProjectionStale;
            if (layer >= s.layout.count) return error.Qwen4StateRange;
            if (r.projection_generation[layer] != r.generation) return error.Qwen4ProjectionStale;
            if (r.projection_valid_rows[layer] < rows) return error.Qwen4ProjectionIncomplete;
            return s.projectionView(layer, rows);
        }
        pub fn saveGdnProjection(s: *Self, layer: usize, rows: usize, projection: View) !void {
            const r = s.frameRotation() orelse return error.Qwen4StatePhase;
            if (!r.rotated or !s.isWorking() or s.phase == .working_full_or_zero or layer >= s.layout.count or rows == 0 or rows > s.rows) return error.Qwen4StatePhase;
            const saved_rows = @min(rows - 1, layout_.Layout.gdnProjectionRows(s.window, r.rollback_window));
            if (saved_rows == 0) {
                r.projection_generation[layer] = r.generation;
                r.projection_valid_rows[layer] = 0;
                return;
            }
            const dest = try s.projectionView(layer, saved_rows);
            if (projection.len < dest.len) return error.Qwen4StateRange;
            try s.backend.copy(dest.buffer, dest.offset, projection.buffer, projection.offset, dest.len);
            r.projection_generation[layer] = r.generation;
            r.projection_valid_rows[layer] = saved_rows;
            if (r.metrics) |m| m.rollback_projection_copy_bytes +|= @intCast(dest.len);
        }
        pub fn noteRecurrentKernelStore(s: *Self, bytes: usize) void {
            if (s.frameRotation()) |r| {
                if (r.metrics) |m| {
                    m.recurrent_kernel_store_bytes +|= @intCast(bytes);
                }
            }
        }
        pub fn noteRecurrentReplay(s: *Self, width: usize, rows: usize) void {
            const m = if (s.frameRotation()) |r| r.metrics else null;
            if (m == null) return;
            const metrics = m.?;
            metrics.replay_rows +|= @intCast(rows);
            metrics.replay_launches +|= 1;
            if (width <= metric_window_limit and rows <= metric_window_limit)
                metrics.replay_rows_by_window_and_accept[width][rows] +|= @intCast(rows);
        }
        /// Validate every GDN layer before any replay kernel is enqueued.
        pub fn validateGdnProjections(s: *const Self, rows: usize) !void {
            if (rows <= 0 or rows >= s.rows) return error.Qwen4StatePhase;
            for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
                if (layer.recurrent.bytes == 0) continue;
                _ = try s.gdnProjection(i, rows);
            }
        }
        /// Prepare a candidate's publication after recurrent work is queued; `keep` publishes it with the other state.
        pub fn prepareRecurrentCommit(s: *Self, count: usize) !void {
            const r = s.frameRotation() orelse return error.Qwen4StatePhase;
            if (!r.rotated or !s.isVerified() or count == 0 or count > s.rows) return error.Qwen4StatePhase;
            if (count < s.rows) try s.validateGdnProjections(count);
            r.recurrent_commit = .{
                .generation = r.generation,
                .accepted_rows = count,
                .candidate_slot = 1 - r.recurrent_current_slot,
            };
        }
        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            if ((!s.isWorking() and !s.isVerified()) or index >= s.rows) return error.Qwen4StateRow;
            if (s.base_flags.in_place) {
                if (index != 0) return error.Qwen4StateRow;
                return s.frame(if (s.base_flags.parity == 1) 0 else 2, range);
            }
            return s.frame(if (s.last_only_run) 2 else index + 2, range);
        }
        /// One layer's outputs occupy the same range in each complete kept frame, separated by the frame stride.
        pub fn rowSpan(s: *const Self, range: layout_.Range) !View {
            var out = try s.row(0, range);
            out.len = if (s.last_only_run) range.bytes else try std.math.add(usize, try std.math.mul(usize, s.rows - 1, s.layout.state_bytes), range.bytes);
            if (out.offset > s.bytes or out.len > s.bytes - out.offset) return error.Qwen4StateRange;
            return out;
        }
        pub fn kv(s: *const Self, range: layout_.Range) !View {
            if (range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
        }
        /// A drafter's cache goes back to `to` rows; later writes replace the rows and pooled blocks past it.
        pub fn rewind(s: *Self, to: usize) !void {
            if (s.phase != .ready or to > s.pos) return error.Qwen4StatePhase;
            s.pos = to;
        }
        pub fn canBegin(s: *const Self, rows: usize) !void {
            return s.canBeginMode(rows, false);
        }
        pub fn canBeginMode(s: *const Self, rows: usize, last_only: bool) !void {
            if (s.phase != .ready) return error.Qwen4StatePhase;
            if (rows == 0 or (!last_only and rows > s.window) or rows > s.layout.capacity - s.pos) return error.Qwen4StateCapacity;
        }
        /// Single-row ping-pong decode: leaves `current` untouched until keep(1) flips parity, with zero copies.
        pub fn beginInPlace(s: *Self) !void {
            if (s.hasFrameRotation()) return error.Qwen4StatePhase;
            try s.canBeginMode(1, false);
            s.base_pos = s.pos;
            s.rows = 1;
            s.base_flags.valid = true;
            s.base_flags.in_place = true;
            s.last_only_run = false;
            s.recorded = @splat(false);
            s.phase = .working;
        }
        pub fn canBeginCommitMode(s: *const Self, rows: usize, last_only: bool, commit_mode: CommitMode) !void {
            try s.canBeginMode(rows, last_only);
            if (s.frameRotation()) |r| if (r.rotated and r.recurrent_bytes != 0 and !last_only and commit_mode == .arbitrary_prefix and rows > 1 and rows > r.rollback_window) return error.Qwen4StateRollbackWindow;
        }
        pub fn commitsArbitraryPrefix(s: *const Self) bool {
            return s.isWorking() and !s.isFullOrZero();
        }
        pub fn begin(s: *Self, rows: usize) !void {
            return s.beginMode(rows, false, .arbitrary_prefix);
        }
        pub fn beginMode(s: *Self, rows: usize, last_only: bool, commit_mode: CommitMode) !void {
            try s.canBeginCommitMode(rows, last_only, commit_mode);
            const r = s.frameRotation();
            if (r) |rotation| {
                if (rotation.rotated and !last_only and rows > 1 and commit_mode == .arbitrary_prefix) try s.ensureRollbackProjections();
                if (rotation.rotated) rotation.generation = try std.math.add(u64, rotation.generation, 1);
                rotation.recurrent_commit = null;
            }
            s.base_flags.valid = false;
            s.poison();
            if (s.base_flags.parity == 1) {
                try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + 2 * s.layout.state_bytes, s.layout.state_bytes);
                s.base_flags.parity = 0;
            }
            try s.backend.copy(s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.buffer, s.layout.kv_bytes, s.layout.state_bytes);
            s.base_pos = s.pos;
            s.rows = rows;
            s.base_flags.valid = true;
            s.base_flags.in_place = false;
            s.last_only_run = last_only;
            s.recorded = @splat(false);
            s.phase = if (commit_mode == .full_or_zero) .working_full_or_zero else .working;
            if (!s.hasFrameRotation() and s.metricsEnabled()) s.noteRecurrentD2DCopy(try s.layout.recurrentPayloadBytes(), .begin);
            s.noteVerificationRound(rows);
        }
        pub fn admit(s: *const Self, rows: usize) !void {
            if (!s.isWorking() or rows != s.rows or rows > s.layout.capacity - s.base_pos) return error.Qwen4StatePhase;
        }
        /// The forward calls this only after its layer's convolution, recurrence and lexical row writes were queued.
        pub fn captured(s: *Self, layer: usize) !void {
            if (!s.isWorking() or layer >= s.layout.count or s.recorded[layer]) return error.Qwen4StatePhase;
            s.recorded[layer] = true;
        }
        pub fn advanced(s: *Self, tokens: []const u32) !void {
            try s.admit(tokens.len);
            for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
                if ((layer.conv.bytes != 0 or layer.ple.bytes != 0) and !s.recorded[i]) return error.Qwen4StateMissingRow;
            }
            for (tokens) |token| if (token >= s.c.vocab) return error.TokenOutOfRange;
            @memcpy(s.tokens[s.base_pos..][0..tokens.len], tokens);
            s.pos = s.base_pos + tokens.len;
            s.phase = if (s.phase == .working_full_or_zero) .verified_full_or_zero else .verified;
        }
        pub fn canKeep(s: *const Self, count: usize) !void {
            if (!s.isVerified() or count > s.rows) return error.Qwen4StatePhase;
            if ((s.last_only_run or s.phase == .verified_full_or_zero) and count != 0 and count != s.rows) return error.Qwen4StatePhase;
        }
        /// The shared lane verifier passes a prefix count; no discarded row's recurrent state is replayed or reused.
        pub fn keep(s: *Self, count: usize) !void {
            try s.canKeep(count);
            if (s.base_flags.in_place) {
                if (count == 1) s.base_flags.parity ^= 1 else if (count != 0) return error.Qwen4StatePhase;
                s.pos = s.base_pos + count;
                s.rows = 0;
                s.base_flags.valid = false;
                s.base_flags.in_place = false;
                s.phase = .ready;
                return;
            }
            const r = s.frameRotation();
            if (r) |rotation| if (rotation.rotated and rotation.recurrent_bytes != 0 and count != 0) {
                const prepared = rotation.recurrent_commit orelse {
                    s.poison();
                    return error.Qwen4RecurrentUnprepared;
                };
                if (prepared.generation != rotation.generation or prepared.accepted_rows != count or
                    prepared.candidate_slot != 1 - rotation.recurrent_current_slot)
                {
                    s.poison();
                    return error.Qwen4RecurrentCommitMismatch;
                }
            };
            const source = if (count == 0) @as(usize, 1) else if (s.last_only_run) @as(usize, 2) else count + 1;
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + source * s.layout.state_bytes, s.layout.state_bytes);
            if (!s.hasFrameRotation() and s.metricsEnabled()) s.noteRecurrentD2DCopy(try s.layout.recurrentPayloadBytes(), .commit);
            if (s.hasFrameRotation() and count != 0) s.rotateRecurrent();
            if (r) |rotation| if (rotation.metrics) |m| {
                if (count == 0) m.zero_accepts +|= 1 else if (count == s.rows) m.full_accepts +|= 1 else m.partial_accepts +|= 1;
            };
            s.noteAcceptedWindow(s.rows, count);
            s.pos = s.base_pos + count;
            s.rows = 0;
            s.base_flags.valid = false;
            s.last_only_run = false;
            if (r) |rotation| rotation.recurrent_commit = null;
            s.phase = .ready;
        }
        /// An interrupted forward rolls back to its untouched base; a failed base copy requires reset instead.
        pub fn abort(s: *Self) !void {
            if (!s.base_flags.valid) return error.Qwen4StateMissingBase;
            if (s.base_flags.in_place) {
                s.pos = s.base_pos;
                s.rows = 0;
                s.base_flags.valid = false;
                s.base_flags.in_place = false;
                s.phase = .ready;
                return;
            }
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.layout.state_bytes);
            if (!s.hasFrameRotation() and s.metricsEnabled()) s.noteRecurrentD2DCopy(try s.layout.recurrentPayloadBytes(), .abort);
            s.pos = s.base_pos;
            s.rows = 0;
            s.base_flags.valid = false;
            s.last_only_run = false;
            if (s.frameRotation()) |rotation| rotation.recurrent_commit = null;
            s.phase = .ready;
        }
    };
}
