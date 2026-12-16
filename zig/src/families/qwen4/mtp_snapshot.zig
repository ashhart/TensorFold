//! The MTP head's cache rows beside a kept prompt state, so a resumed prompt drafts from the head a cold pass builds.
const std = @import("std");
const cfg = @import("config.zig");
const state_ = @import("state.zig");
pub fn Part(comptime B: type) type {
    return struct {
        const Self = @This();
        const State = state_.State(B);
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        capacity: usize,
        buffer: B.Buffer,
        bytes: usize,
        /// The head's history: the token after each kept target row, from row `shift` on.
        tokens: []u32,
        /// Target rows the head left out before its first row; its rows cover target rows [shift, shift + tokens.len).
        shift: u64,
        charged: u64,
        /// The head's cache holds whole rows only: no recurrent frame or lexical history could be cut at a row.
        fn rowsOnly(state: *const State) !void {
            if (state.layout.state_bytes != 0 or state.layout.history_bytes != 0) return error.Qwen4MtpSnapshotLayout;
        }
        pub fn deviceBytes(c: *const cfg.Config, layout: anytype, rows: usize) !usize {
            return layout.savedBytes(c, rows);
        }
        /// The most a part of `rows` head rows holds: its device rows, its tokens and itself.
        pub fn charge(c: *const cfg.Config, layout: anytype, rows: usize) !u64 {
            const host = try std.math.add(u64, @sizeOf(Self), try std.math.mul(u64, rows, 4));
            return std.math.add(u64, try B.allocationBytes(try deviceBytes(c, layout, rows)), host);
        }
        /// Storage for the head's ready rows and their tokens; open queues no work (fill copies the rows).
        pub fn open(a: std.mem.Allocator, state: *const State, shift: u64) !Self {
            if (state.phase != .ready or state.pos == 0) return error.Qwen4MtpSnapshotPhase;
            try rowsOnly(state);
            const n = try deviceBytes(state.c, state.layout, state.pos);
            const charged = try charge(state.c, state.layout, state.pos);
            const tokens = try a.dupe(u32, state.history());
            errdefer a.free(tokens);
            return .{ .a = a, .backend = state.backend, .c = state.c, .capacity = state.layout.capacity, .buffer = try state.backend.allocate(n), .bytes = n, .tokens = tokens, .shift = shift, .charged = charged };
        }
        /// Queues copies of the rows open measured; the caller drains the queue before the part is read.
        pub fn fill(p: *Self, state: *State) !void {
            if (p.backend != state.backend or p.c != state.c or state.phase != .ready or state.pos != p.tokens.len) return error.Qwen4MtpSnapshotPhase;
            if (!std.mem.eql(u32, p.tokens, state.history())) return error.Qwen4MtpSnapshotPhase;
            try p.move(state, true);
        }
        pub fn deinitDrained(p: *Self) void {
            p.backend.release(p.buffer);
            p.a.free(p.tokens);
            p.* = undefined;
        }
        /// The head's cache becomes the kept rows; a failed copy leaves `state` poisoned for the owner's reset.
        pub fn restore(p: *Self, state: *State) !void {
            if (p.backend != state.backend or p.c != state.c or p.capacity != state.layout.capacity) return error.Qwen4MtpSnapshotIdentity;
            if (state.phase != .ready and state.phase != .empty) return error.Qwen4MtpSnapshotPhase;
            try rowsOnly(state);
            state.poison();
            try p.move(state, false);
            @memcpy(state.tokens[0..p.tokens.len], p.tokens);
            state.pos = p.tokens.len;
            state.base_pos = p.tokens.len;
            state.rows = 0;
            state.base_valid = false;
            state.phase = .ready;
        }
        fn piece(p: *Self, state: *State, offset: usize, n: usize, cursor: *usize, save: bool) !void {
            if (n == 0) return;
            if (cursor.* > p.bytes or n > p.bytes - cursor.*) return error.Qwen4MtpSnapshotLayout;
            if (save) try p.backend.copy(p.buffer, cursor.*, state.buffer, offset, n) else try p.backend.copy(state.buffer, offset, p.buffer, cursor.*, n);
            cursor.* += n;
        }
        fn move(p: *Self, state: *State, save: bool) !void {
            const rows = p.tokens.len;
            if (rows > state.layout.capacity) return error.Qwen4MtpSnapshotLayout;
            var cursor: usize = 0;
            for (state.layout.layers[0..state.layout.count]) |layer| {
                if (layer.key.bytes == 0) continue;
                const kv = rows * p.c.kv_heads * p.c.head_dim * 2;
                try p.piece(state, layer.key.offset, kv, &cursor, save);
                try p.piece(state, layer.value.offset, kv, &cursor, save);
                try p.piece(state, layer.index.offset, rows * p.c.index_dim * 2, &cursor, save);
                try p.piece(state, layer.pooled.offset, rows / p.c.index_ratio * p.c.index_dim * 2, &cursor, save);
            }
            if (cursor != p.bytes) return error.Qwen4MtpSnapshotLayout;
        }
    };
}
