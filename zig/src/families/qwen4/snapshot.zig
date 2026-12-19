//! Prompt states pack only the kept prefix and complete QSA blocks; all copies stay on the owning inference queue.
const std = @import("std");
const cfg = @import("config.zig");
const state_ = @import("state.zig");
const layout_ = @import("state_layout.zig");
pub fn Snapshot(comptime B: type) type {
    return struct {
        const Self = @This();
        const State = state_.State(B);
        pub const Head = @import("mtp_snapshot.zig").Part(B);
        const Slot = struct {
            physical_layer: usize,
            pass_index: usize,
            conv: layout_.Range,
            recurrent: layout_.Range,
            ple: layout_.Range,
            history: layout_.Range,
            components: u4,
        };
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        key: [32]u8,
        buffer: B.Buffer,
        tokens: []u32,
        layout_slots: []Slot,
        state_bytes: usize,
        history_bytes: usize,
        ratio: usize,
        at: usize,
        bytes: usize,
        payload_bytes: usize,
        charged: u64,
        ready: bool = false,
        last_valid: bool = false,
        retained_next: ?*Self = null,
        /// The MTP head's rows up to `at`, when the drafter could keep them (charged with this state).
        head: ?Head = null,
        pub fn deviceBytes(s: *const State) !usize {
            return std.math.add(usize, (try s.layout.savedBytes(s.c, s.pos)) - s.layout.history_bytes, try std.math.mul(usize, s.c.vocab, 2));
        }
        fn deviceBytesAt(state: *const State, at: usize) !struct { total: usize, payload: usize } {
            const saved = try state.layout.savedBytes(state.c, at);
            if (saved < state.layout.history_bytes) return error.Qwen4SnapshotLayout;
            const payload = saved - state.layout.history_bytes;
            const logits = try std.math.mul(usize, state.c.vocab, 2);
            return .{ .total = try std.math.add(usize, payload, logits), .payload = payload };
        }
        pub fn charge(s: *const State) !u64 {
            const slots = try std.math.mul(u64, s.layout.count, @sizeOf(Slot));
            const tokens = try std.math.mul(u64, s.pos, 4);
            return std.math.add(u64, try B.allocationBytes(try deviceBytes(s)), try std.math.add(u64, @sizeOf(Self), try std.math.add(u64, tokens, slots)));
        }
        /// Open queues no work. A failed capture leaves this owner available for close or a successful drain retry.
        pub fn open(a: std.mem.Allocator, s: *const State, key: [32]u8, budget: u64) !Self {
            if (s.phase != .ready) return error.Qwen4SnapshotPhase;
            const charged = try charge(s);
            if (charged > budget) return error.Qwen4SnapshotBudget;
            const tokens = try a.dupe(u32, s.history());
            errdefer a.free(tokens);
            const slots = try a.alloc(Slot, s.layout.count);
            errdefer a.free(slots);
            for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
                const identity = s.layout.identity(i);
                slots[i] = .{
                    .physical_layer = identity.physical_layer,
                    .pass_index = identity.pass_index,
                    .conv = layer.conv,
                    .recurrent = layer.recurrent,
                    .ple = layer.ple,
                    .history = layer.history,
                    .components = @as(u4, @intFromBool(layer.key.bytes != 0)) |
                        (@as(u4, @intFromBool(layer.value.bytes != 0)) << 1) |
                        (@as(u4, @intFromBool(layer.index.bytes != 0)) << 2) |
                        (@as(u4, @intFromBool(layer.pooled.bytes != 0)) << 3),
                };
            }
            const n = try deviceBytes(s);
            return .{
                .a = a,
                .backend = s.backend,
                .c = s.c,
                .key = key,
                .buffer = try s.backend.allocate(n),
                .tokens = tokens,
                .layout_slots = slots,
                .state_bytes = s.layout.state_bytes,
                .history_bytes = s.layout.history_bytes,
                .ratio = s.layout.ratio,
                .at = s.pos,
                .bytes = n,
                .payload_bytes = n - s.c.vocab * 2,
                .charged = charged,
            };
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        pub fn deinitDrained(s: *Self) void {
            if (s.head) |*h| h.deinitDrained();
            s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.a.free(s.layout_slots);
            s.* = undefined;
        }
        /// Takes `part` (the head's rows ending at this state's `at`) with its charge.
        pub fn attachHead(s: *Self, part: Head) !void {
            if (s.head != null or !s.ready or part.shift + part.tokens.len != s.at) return error.Qwen4MtpSnapshotPhase;
            s.charged = try std.math.add(u64, s.charged, part.charged);
            s.head = part;
        }
        fn valid(s: *const Self, state: *const State, key: [32]u8) !void {
            if (s.backend != state.backend or s.c != state.c or !std.mem.eql(u8, &s.key, &key)) return error.Qwen4SnapshotIdentity;
            if (s.at > state.layout.capacity) return error.Qwen4SnapshotCapacity;
            if (s.tokens.len != s.at) return error.Qwen4SnapshotTokens;
            if (state.layout.state_bytes != s.state_bytes or
                state.layout.history_bytes != s.history_bytes or
                state.layout.ratio != s.ratio or
                state.layout.count != s.layout_slots.len)
                return error.Qwen4SnapshotDestination;
            for (state.layout.layers[0..state.layout.count], 0..) |layer, i| {
                const saved = s.layout_slots[i];
                const identity = state.layout.identity(i);
                const components: u4 = @as(u4, @intFromBool(layer.key.bytes != 0)) |
                    (@as(u4, @intFromBool(layer.value.bytes != 0)) << 1) |
                    (@as(u4, @intFromBool(layer.index.bytes != 0)) << 2) |
                    (@as(u4, @intFromBool(layer.pooled.bytes != 0)) << 3);
                if (saved.physical_layer != identity.physical_layer or saved.pass_index != identity.pass_index or
                    !std.meta.eql(saved.conv, layer.conv) or !std.meta.eql(saved.recurrent, layer.recurrent) or
                    !std.meta.eql(saved.ple, layer.ple) or !std.meta.eql(saved.history, layer.history) or
                    saved.components != components)
                    return error.Qwen4SnapshotDestination;
            }
            const extent = try deviceBytesAt(state, s.at);
            if (s.bytes != extent.total or s.payload_bytes != extent.payload or s.payload_bytes > s.bytes) return error.Qwen4SnapshotLayout;
            if (s.bytes - s.payload_bytes != try std.math.mul(usize, s.c.vocab, 2)) return error.Qwen4SnapshotLayout;
            if (try bufferExtent(s.buffer) < s.bytes) return error.Qwen4SnapshotExtent;
        }
        /// Query the physical extent using the storage backend's buffer representation.
        fn bufferExtent(buffer: B.Buffer) !usize {
            const T = B.Buffer;
            const n = switch (@typeInfo(T)) {
                .pointer => buffer.len,
                .@"struct" => if (@hasDecl(T, "length")) buffer.length() else buffer.len,
                else => @compileError("Qwen4 snapshot buffer must expose its byte extent"),
            };
            return std.math.cast(usize, n) orelse error.Qwen4SnapshotExtent;
        }
        fn validateLogits(c: *const cfg.Config, last: anytype) !void {
            const bytes = try std.math.mul(usize, c.vocab, 2);
            if (last.kind != .bf16 or last.rows != 1 or last.width != c.vocab) return error.Qwen4SnapshotLogits;
            const extent = bufferExtent(last.buffer) catch return error.Qwen4SnapshotLogits;
            if (last.offset > extent or bytes > extent - last.offset) return error.Qwen4SnapshotLogits;
            if (@hasField(@TypeOf(last), "allocation_bytes")) {
                if (last.allocation_bytes != 0 and last.allocation_bytes != bytes) return error.Qwen4SnapshotLogits;
            }
        }
        fn cachePiece(s: *Self, state: *State, layer: usize, component: @import("kv_pages.zig").Part, rows: usize, cursor: *usize, save: bool) !void {
            const row_bytes = if (component == .key or component == .value)
                try std.math.mul(usize, try std.math.mul(usize, s.c.kv_heads, s.c.head_dim), 2)
            else
                try std.math.mul(usize, s.c.index_dim, 2);
            const n = try std.math.mul(usize, rows, row_bytes);
            if (cursor.* > s.payload_bytes or n > s.payload_bytes - cursor.*) return error.Qwen4SnapshotLayout;
            try state.copyKvRows(s.buffer, cursor.*, layer, component, 0, rows, save);
            cursor.* += n;
        }
        fn move(s: *Self, state: *State, save: bool) !void {
            var cursor: usize = 0;
            try state.copyCurrentState(s.buffer, cursor, save);
            cursor += state.layout.state_bytes;
            for (state.layout.layers[0..state.layout.count], 0..) |layer, i| {
                if (layer.key.bytes == 0) continue;
                try s.cachePiece(state, i, .key, s.at, &cursor, save);
                try s.cachePiece(state, i, .value, s.at, &cursor, save);
                try s.cachePiece(state, i, .index, s.at, &cursor, save);
                try s.cachePiece(state, i, .pooled, s.at / s.c.index_ratio, &cursor, save);
            }
            if (cursor != s.payload_bytes) return error.Qwen4SnapshotLayout;
        }
        pub fn capture(s: *Self, state: *State, key: [32]u8) !void {
            try s.valid(state, key);
            if (state.phase != .ready or state.pos != s.at or !std.mem.eql(u32, s.tokens, state.history())) return error.Qwen4SnapshotPhase;
            s.ready = false;
            s.last_valid = false;
            try s.move(state, true);
            s.ready = true;
        }
        /// Keeping the final logits allows a fully cached prompt to draw its first token without replaying a row.
        pub fn captureWithLogits(s: *Self, state: *State, key: [32]u8, last: anytype) !void {
            try validateLogits(s.c, last);
            try s.capture(state, key);
            s.ready = false;
            try s.backend.copy(s.buffer, s.payload_bytes, last.buffer, last.offset, s.c.vocab * 2);
            s.last_valid = true;
            s.ready = true;
        }
        pub fn admitRestore(s: *const Self, state: *const State, key: [32]u8) !void {
            try s.valid(state, key);
            if (!s.ready or (state.phase != .ready and state.phase != .empty)) return error.Qwen4SnapshotPhase;
            if (state.paged != null and (state.pos != 0 or state.rows != 0 or state.base_valid)) return error.Qwen4SnapshotDestination;
        }
        fn restorePrepared(s: *Self, state: *State) !void {
            state.poison();
            try s.move(state, false);
            @memcpy(state.tokens[0..s.at], s.tokens);
            state.pos = s.at;
            state.base_pos = s.at;
            state.rows = 0;
            state.base_valid = false;
            state.phase = .ready;
        }
        fn prepareRestore(state: *State, rows: usize) !void {
            state.prepareKvRestore(rows) catch |err| {
                if (err == error.Qwen4KvReservationRefused) return error.LaneMemory;
                state.poison(); // table or page preparation may have partially published device state
                return err;
            };
        }
        pub fn restore(s: *Self, state: *State, key: [32]u8) !void {
            try s.admitRestore(state, key);
            try prepareRestore(state, s.at);
            try s.restorePrepared(state);
        }
        pub fn restoreWithLogits(s: *Self, state: *State, key: [32]u8, last: anytype) !void {
            try s.admitRestore(state, key);
            if (!s.last_valid) return error.Qwen4SnapshotLogits;
            try validateLogits(s.c, last);
            try prepareRestore(state, s.at);
            errdefer state.poison();
            try s.restorePrepared(state);
            try s.backend.copy(last.buffer, last.offset, s.buffer, s.payload_bytes, s.c.vocab * 2);
        }
    };
}
