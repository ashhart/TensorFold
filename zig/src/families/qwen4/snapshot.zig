//! Prompt states pack only the kept prefix and complete QSA blocks; all copies stay on the owning inference queue.
const std = @import("std");
const cfg = @import("config.zig");
const state_ = @import("state.zig");
const q8 = @import("gdn_state_int8.zig");
/// exact keeps every byte on the device; int8 (opt-in) rests each kept GDN recurrent state on the host as INT8.
pub const Tier = enum { exact, int8 };
/// The default owner: the exact tier, whose fields, size and charge are the FP32 snapshot's own.
pub fn Snapshot(comptime B: type) type {
    return Tiered(B, .exact);
}
/// An owner at `tier`; only the INT8 type holds the host rest, so exact owners keep their size and charge.
pub fn Tiered(comptime B: type, comptime tier: Tier) type {
    const int8 = tier == .int8;
    return struct {
        const Self = @This();
        const State = state_.State(B);
        pub const snap_tier = tier;
        /// The INT8 tier reads a kept state back to the host and writes a restored one on the inference queue.
        pub const tier_supported = @hasDecl(B, "read") and @hasDecl(B, "write");
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        key: [32]u8,
        buffer: B.Buffer,
        tokens: []u32,
        at: usize,
        bytes: usize,
        payload_bytes: usize,
        charged: u64,
        ready: bool = false,
        last_valid: bool = false,
        retained_next: ?*Self = null,
        rest: if (int8) []u8 else void = if (int8) &.{} else {},
        rested: if (int8) bool else void = if (int8) false else {},
        pub fn deviceBytes(s: *const State) !usize {
            return std.math.add(usize, (try s.layout.savedBytes(s.c, s.pos)) - s.layout.history_bytes, try std.math.mul(usize, s.c.vocab, 2));
        }
        pub fn charge(s: *const State) !u64 {
            if (comptime int8) return chargeRest(s);
            return std.math.add(u64, try B.allocationBytes(try deviceBytes(s)), try std.math.add(u64, @sizeOf(Self), try std.math.mul(u64, s.pos, 4)));
        }
        fn shape(c: *const cfg.Config) !q8.Shape {
            const cast = std.math.cast;
            return .{ .heads = cast(u32, c.value_heads) orelse return error.Qwen4SnapshotTier, .value_dim = cast(u32, c.value_dim) orelse return error.Qwen4SnapshotTier, .key_dim = cast(u32, c.key_dim) orelse return error.Qwen4SnapshotTier };
        }
        /// Host bytes of an INT8 rest: one framed state per GDN layer.
        pub fn restBytes(s: *const State) !usize {
            const one = try (try shape(s.c)).frameBytes();
            var n: usize = 0;
            for (s.layout.layers[0..s.layout.count]) |layer| {
                if (layer.recurrent.bytes != 0) n = try std.math.add(usize, n, one);
            }
            return n;
        }
        /// The device copy this owner keeps: every byte when exact, the frame less its recurrent ranges for INT8.
        pub fn ownBytes(s: *const State) !usize {
            const n = try deviceBytes(s);
            return if (comptime int8) n - s.layout.recurrentBytes() else n;
        }
        /// An INT8 rest charges its smaller device copy, its host frames and its own larger owner.
        fn chargeRest(s: *const State) !u64 {
            const host = try std.math.add(u64, try restBytes(s), try std.math.add(u64, @sizeOf(Self), try std.math.mul(u64, s.pos, 4)));
            return std.math.add(u64, try B.allocationBytes(try ownBytes(s)), host);
        }
        /// Open queues no work. A failed capture leaves this owner available for close or a successful drain retry.
        pub fn open(a: std.mem.Allocator, s: *const State, key: [32]u8, budget: u64) !Self {
            if (s.phase != .ready) return error.Qwen4SnapshotPhase;
            if (int8 and !tier_supported) return error.Qwen4SnapshotTier;
            const charged = try charge(s);
            if (charged > budget) return error.Qwen4SnapshotBudget;
            const tokens = try a.dupe(u32, s.history());
            errdefer a.free(tokens);
            const rest = if (comptime int8) try a.alloc(u8, try restBytes(s)) else {};
            errdefer if (comptime int8) a.free(rest);
            const n = try ownBytes(s);
            return .{ .a = a, .backend = s.backend, .c = s.c, .key = key, .buffer = try s.backend.allocate(n), .tokens = tokens, .at = s.pos, .bytes = n, .payload_bytes = n - s.c.vocab * 2, .charged = charged, .rest = rest };
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        pub fn deinitDrained(s: *Self) void {
            s.backend.release(s.buffer);
            s.a.free(s.tokens);
            if (comptime int8) s.a.free(s.rest);
            s.* = undefined;
        }
        fn valid(s: *const Self, state: *const State, key: [32]u8) !void {
            if (s.backend != state.backend or s.c != state.c or !std.mem.eql(u8, &s.key, &key)) return error.Qwen4SnapshotIdentity;
            if (s.at > state.layout.capacity) return error.Qwen4SnapshotCapacity;
        }
        fn piece(s: *Self, state: *State, offset: usize, n: usize, cursor: *usize, save: bool) !void {
            if (n == 0) return;
            if (cursor.* > s.bytes or n > s.bytes - cursor.*) return error.Qwen4SnapshotLayout;
            if (save) try s.backend.copy(s.buffer, cursor.*, state.buffer, offset, n) else try s.backend.copy(state.buffer, offset, s.buffer, cursor.*, n);
            cursor.* += n;
        }
        /// The INT8 tier leaves each recurrent range out of the device copy; settle and restore carry it instead.
        fn frame(s: *Self, state: *State, cursor: *usize, save: bool) !void {
            const base = state.layout.kv_bytes;
            if (comptime !int8) return s.piece(state, base, state.layout.state_bytes, cursor, save);
            var at: usize = 0;
            for (state.layout.layers[0..state.layout.count]) |layer| {
                if (layer.recurrent.bytes == 0) continue;
                if (layer.recurrent.offset < at) return error.Qwen4SnapshotLayout;
                try s.piece(state, base + at, layer.recurrent.offset - at, cursor, save);
                at = layer.recurrent.offset + layer.recurrent.bytes;
            }
            if (at > state.layout.state_bytes) return error.Qwen4SnapshotLayout;
            try s.piece(state, base + at, state.layout.state_bytes - at, cursor, save);
        }
        fn move(s: *Self, state: *State, save: bool) !void {
            var cursor: usize = 0;
            try s.frame(state, &cursor, save);
            for (state.layout.layers[0..state.layout.count]) |layer| {
                if (layer.key.bytes == 0) continue;
                const kv = s.at * s.c.kv_heads * s.c.head_dim * 2;
                try s.piece(state, layer.key.offset, kv, &cursor, save);
                try s.piece(state, layer.value.offset, kv, &cursor, save);
                try s.piece(state, layer.index.offset, s.at * s.c.index_dim * 2, &cursor, save);
                try s.piece(state, layer.pooled.offset, s.at / s.c.index_ratio * s.c.index_dim * 2, &cursor, save);
            }
            if (cursor != s.payload_bytes) return error.Qwen4SnapshotLayout;
        }
        pub fn capture(s: *Self, state: *State, key: [32]u8) !void {
            try s.valid(state, key);
            if (state.phase != .ready or state.pos != s.at or !std.mem.eql(u32, s.tokens, state.history())) return error.Qwen4SnapshotPhase;
            s.ready = false;
            s.last_valid = false;
            if (comptime int8) s.rested = false;
            try s.move(state, true);
            s.ready = true;
        }
        /// Keeping the final logits allows a fully cached prompt to draw its first token without replaying a row.
        pub fn captureWithLogits(s: *Self, state: *State, key: [32]u8, last: anytype) !void {
            if (last.kind != .bf16 or last.rows != 1 or last.width != s.c.vocab) return error.Qwen4SnapshotLogits;
            try s.capture(state, key);
            s.ready = false;
            try s.backend.copy(s.buffer, s.payload_bytes, last.buffer, last.offset, s.c.vocab * 2);
            s.last_valid = true;
            s.ready = true;
        }
        /// One f32 state's host scratch for the INT8 tier, taken before any frame is touched; empty when exact.
        fn scratch(s: *const Self) ![]f32 {
            return if (comptime !int8) &.{} else s.a.alloc(f32, try (try shape(s.c)).elements());
        }
        /// After the capture drained: frames each recurrent state of the unchanged source as INT8; it stays FP32.
        pub fn settle(s: *Self, state: *State, key: [32]u8) !void {
            if (comptime !int8) return;
            try s.valid(state, key);
            if (!s.ready or state.phase != .ready or state.pos != s.at or !std.mem.eql(u32, s.tokens, state.history())) return error.Qwen4SnapshotPhase;
            if (comptime !tier_supported) return error.Qwen4SnapshotTier;
            s.rested = false;
            const values = try s.scratch();
            defer s.a.free(values);
            const sh = try shape(s.c);
            const one = try sh.frameBytes();
            var at: usize = 0;
            for (state.layout.layers[0..state.layout.count]) |layer| {
                if (layer.recurrent.bytes == 0) continue;
                if (layer.recurrent.bytes != values.len * 4 or one > s.rest.len - at) return error.Qwen4SnapshotLayout;
                try s.backend.read(state.buffer, state.layout.kv_bytes + layer.recurrent.offset, std.mem.sliceAsBytes(values));
                try q8.encode(sh, values, s.rest[at..][0..one]);
                at += one;
            }
            if (at != s.rest.len) return error.Qwen4SnapshotLayout;
            s.rested = true;
        }
        fn verifyRest(s: *const Self) !void {
            if (!s.rested) return error.Qwen4SnapshotPhase;
            const sh = try shape(s.c);
            const one = try sh.frameBytes();
            if (s.rest.len % one != 0) return error.Qwen4SnapshotLayout;
            var at: usize = 0;
            while (at < s.rest.len) : (at += one) try q8.verify(s.rest[at..][0..one], sh);
        }
        /// Queues each dequantized recurrent state into the restored current frame, after the frame's own copies.
        fn unrest(s: *Self, state: *State, values: []f32) !void {
            if (comptime !tier_supported) return error.Qwen4SnapshotTier;
            const sh = try shape(s.c);
            const one = try sh.frameBytes();
            var at: usize = 0;
            for (state.layout.layers[0..state.layout.count]) |layer| {
                if (layer.recurrent.bytes == 0) continue;
                if (layer.recurrent.bytes != values.len * 4 or one > s.rest.len - at) return error.Qwen4SnapshotLayout;
                try q8.decode(s.rest[at..][0..one], sh, values);
                try s.backend.write(state.buffer, state.layout.kv_bytes + layer.recurrent.offset, std.mem.sliceAsBytes(values));
                at += one;
            }
            if (at != s.rest.len) return error.Qwen4SnapshotLayout;
        }
        pub fn admitRestore(s: *const Self, state: *const State, key: [32]u8) !void {
            try s.valid(state, key);
            if (!s.ready or (state.phase != .ready and state.phase != .empty)) return error.Qwen4SnapshotPhase;
            if (comptime int8) try s.verifyRest();
        }
        pub fn restore(s: *Self, state: *State, key: [32]u8) !void {
            try s.admitRestore(state, key);
            const values = try s.scratch();
            defer if (comptime int8) s.a.free(values);
            state.poison();
            try s.move(state, false);
            if (comptime int8) try s.unrest(state, values);
            @memcpy(state.tokens[0..s.at], s.tokens);
            state.pos = s.at;
            state.base_pos = s.at;
            state.rows = 0;
            state.base_valid = false;
            state.phase = .ready;
        }
        pub fn restoreWithLogits(s: *Self, state: *State, key: [32]u8, last: anytype) !void {
            try s.admitRestore(state, key);
            if (!s.last_valid or last.kind != .bf16 or last.rows != 1 or last.width != s.c.vocab) return error.Qwen4SnapshotLogits;
            errdefer state.poison();
            try s.restore(state, key);
            try s.backend.copy(last.buffer, last.offset, s.buffer, s.payload_bytes, s.c.vocab * 2);
        }
    };
}
