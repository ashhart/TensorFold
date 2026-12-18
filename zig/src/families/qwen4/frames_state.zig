//! Unserved replay prototype; the served State and Slot never instantiate this owner.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
pub fn State(comptime B: type) type {
    const Base = @import("state.zig").State(B);
    return struct {
        const Self = @This();
        pub const View = Base.View;
        pub const Replay = struct { ctx: *anyopaque, run: *const fn (*anyopaque, usize, u64, usize, View, View, View) anyerror!void };
        state: Base,
        replay: ?Replay = null,
        generation: u64 = 0,
        pub fn open(a: std.mem.Allocator, b: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64) !Self {
            return .{ .state = try Base.open(a, b, c, capacity, window, budget) };
        }
        pub fn close(s: *Self) !void {
            try s.state.close();
        }
        pub fn reset(s: *Self) !void {
            try s.state.reset();
            s.generation +%= 1;
        }
        pub fn current(s: *const Self, range: layout_.Range) !View {
            return s.state.current(range);
        }
        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.state.base(range);
        }
        pub fn canBeginMode(s: *const Self, rows: usize, last_only: bool) !void {
            try s.state.canBeginMode(rows, last_only);
            if (s.replay != null and rows > s.state.window) return error.Qwen4StateCapacity;
        }
        pub fn begin(s: *Self, rows: usize) !void {
            return s.beginMode(rows, false);
        }
        pub fn beginMode(s: *Self, rows: usize, last_only: bool) !void {
            try s.canBeginMode(rows, last_only);
            try s.state.beginMode(rows, last_only);
            s.generation +%= 1;
        }
        fn replaying(s: *const Self) bool {
            return s.replay != null and s.state.last_only_run;
        }
        fn recurrent(s: *const Self, range: layout_.Range) !bool {
            const n = s.state.layout.state_bytes;
            if (range.offset > n or range.bytes > n - range.offset) return error.Qwen4StateRange;
            for (s.state.layout.layers[0..s.state.layout.count]) |layer| {
                const r = layer.recurrent;
                if (r.bytes != 0 and range.bytes != 0 and range.offset < r.offset + r.bytes and r.offset < range.offset + range.bytes) return true;
            }
            return false;
        }
        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            const b = &s.state;
            if ((b.phase != .working and b.phase != .verified) or index >= b.rows) return error.Qwen4StateRow;
            if (!s.replaying()) return b.row(index, range);
            if (try s.recurrent(range)) return error.Qwen4StateNoRows;
            const v = try b.current(range);
            return .{ .buffer = v.buffer, .offset = v.offset + (index + 2) * b.layout.state_bytes, .len = v.len };
        }
        pub fn rowSpan(s: *const Self, range: layout_.Range) !View {
            const b = &s.state;
            if (!s.replaying()) return b.rowSpan(range);
            if (b.phase != .working and b.phase != .verified) return error.Qwen4StateRow;
            if (try s.recurrent(range)) return b.rowSpan(range);
            var out = try s.row(0, range);
            out.len = try std.math.add(usize, try std.math.mul(usize, b.rows - 1, b.layout.state_bytes), range.bytes);
            if (out.offset > b.bytes or out.len > b.bytes - out.offset) return error.Qwen4StateRange;
            return out;
        }
        pub fn keep(s: *Self, count: usize) !void {
            const b = &s.state;
            if (b.phase != .verified or count > b.rows) return error.Qwen4StatePhase;
            if (!s.replaying()) {
                try b.keep(count);
                s.generation +%= 1;
                return;
            }
            const r = s.replay.?;
            const at = b.layout.kv_bytes;
            const n = b.layout.state_bytes;
            b.poison();
            if (count == 0) try b.backend.copy(b.buffer, at, b.buffer, at + n, n) else {
                if (count < b.rows) for (b.layout.layers[0..b.layout.count], 0..) |layer, i| {
                    if (layer.recurrent.bytes != 0) try r.run(r.ctx, i, s.generation, count, try b.base(layer.conv), try b.base(layer.recurrent), .{ .buffer = b.buffer, .offset = at + 2 * n + layer.recurrent.offset, .len = layer.recurrent.bytes });
                };
                try b.backend.copy(b.buffer, at, b.buffer, at + (count + 1) * n, n);
                for (b.layout.layers[0..b.layout.count]) |layer| {
                    if (layer.recurrent.bytes != 0) try b.backend.copy(b.buffer, at + layer.recurrent.offset, b.buffer, at + 2 * n + layer.recurrent.offset, layer.recurrent.bytes);
                }
            }
            b.pos = b.base_pos + count;
            b.rows = 0;
            b.base_valid = false;
            b.last_only_run = false;
            s.generation +%= 1;
            b.phase = .ready;
        }
        pub fn abort(s: *Self) !void {
            try s.state.abort();
            s.generation +%= 1;
        }
        pub fn restore(s: *Self, snapshot: anytype, key: [32]u8) !void {
            try snapshot.restore(&s.state, key);
            s.generation +%= 1;
        }
    };
}
