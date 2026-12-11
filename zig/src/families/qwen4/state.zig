//! One stream owns its KV prefix and recurrent frames; queue-ordered copies commit exactly the accepted row.
const std = @import("std");
const cfg = @import("config.zig");
const tree_meta = @import("tree_meta.zig");
const layout_ = @import("state_layout.zig");
pub fn State(comptime B: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: B.Buffer, offset: usize, len: usize };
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
        const Phase = enum { empty, ready, working, verified, poisoned };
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
        base_valid: bool = false,
        last_only_run: bool = false,
        tree: ?tree_meta.TreeInfo = null,
        vision: ?Vision = null,
        recorded: [cfg.max_layers]bool = @splat(false),
        /// Allocation alone queues no writes; reset initializes the frame after ownership has transferred.
        pub fn openWithLayout(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, layout: layout_.Layout, window: usize, budget: u64) !Self {
            if (layout.capacity == 0 or layout.capacity > c.context or layout.count == 0 or layout.count > cfg.max_layers) return error.Qwen4StateCapacity;
            const n = try layout.deviceBytes(window);
            if (try B.allocationBytes(n) > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, layout.capacity);
            errdefer a.free(tokens);
            return .{ .a = a, .backend = backend, .c = c, .layout = layout, .buffer = try backend.allocate(n), .tokens = tokens, .window = window, .bytes = n };
        }
        pub fn open(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, capacity: usize, window: usize, budget: u64) !Self {
            return openWithLayout(a, backend, c, try layout_.Layout.of(c, capacity), window, budget);
        }
        pub fn close(s: *Self) !void {
            try s.backend.drain();
            s.deinitDrained();
        }
        /// The engine may drain all its slots once; a failed drain must retain every slot instead.
        pub fn deinitDrained(s: *Self) void {
            s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.* = undefined;
        }
        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.phase = .poisoned;
        }
        pub fn reset(s: *Self) !void {
            s.poison();
            try s.backend.zero(s.buffer, s.layout.kv_bytes, s.bytes - s.layout.kv_bytes);
            s.pos = 0;
            s.base_pos = 0;
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.tree = null;
            s.vision = null;
            s.phase = .ready;
        }
        pub fn layers(s: *const Self) usize {
            return s.layout.count;
        }
        pub fn history(s: *const Self) []const u32 {
            return s.tokens[0..s.pos];
        }
        fn frame(s: *const Self, slot: usize, range: layout_.Range) !View {
            if (slot > s.window + 1 or range.offset > s.layout.state_bytes or range.bytes > s.layout.state_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = s.layout.kv_bytes + slot * s.layout.state_bytes + range.offset, .len = range.bytes };
        }
        pub fn current(s: *const Self, range: layout_.Range) !View {
            return s.frame(0, range);
        }
        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.frame(1, range);
        }
        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            if ((s.phase != .working and s.phase != .verified) or index >= s.rows) return error.Qwen4StateRow;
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
        pub fn begin(s: *Self, rows: usize) !void {
            return s.beginMode(rows, false);
        }
        pub fn beginMode(s: *Self, rows: usize, last_only: bool) !void {
            try s.canBeginMode(rows, last_only);
            s.base_valid = false;
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.buffer, s.layout.kv_bytes, s.layout.state_bytes);
            s.base_pos = s.pos;
            s.rows = rows;
            s.base_valid = true;
            s.last_only_run = last_only;
            s.tree = null;
            s.recorded = @splat(false);
            s.phase = .working;
        }
        pub fn beginTree(s: *Self, rows: usize, parents: []const i32) !void {
            if (parents.len != rows) return error.Qwen4TreeShape;
            if (tree_meta.TreeInfo.isChain(parents)) return s.begin(rows);
            const info = try tree_meta.TreeInfo.fromParents(parents);
            try s.begin(rows);
            s.tree = info;
        }
        pub fn admit(s: *const Self, rows: usize) !void {
            if (s.phase != .working or rows != s.rows or rows > s.layout.capacity - s.base_pos) return error.Qwen4StatePhase;
        }
        /// The forward calls this only after its layer's convolution, recurrence and lexical row writes were queued.
        pub fn captured(s: *Self, layer: usize) !void {
            if (s.phase != .working or layer >= s.layout.count or s.recorded[layer]) return error.Qwen4StatePhase;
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
            s.phase = .verified;
        }
        /// The shared lane verifier passes a prefix count; no discarded row's recurrent state is replayed or reused.
        pub fn keep(s: *Self, count: usize) !void {
            if (s.phase != .verified or count > s.rows) return error.Qwen4StatePhase;
            if (s.last_only_run and count != 0 and count != s.rows) return error.Qwen4StatePhase;
            const source = if (count == 0) @as(usize, 1) else if (s.last_only_run) @as(usize, 2) else count + 1;
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + source * s.layout.state_bytes, s.layout.state_bytes);
            s.pos = s.base_pos + count;
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.tree = null;
            s.phase = .ready;
        }
        /// Commit an accepted tree path after KV/index compaction; copies the path's final recurrent frame.
        pub fn keepPath(s: *Self, path: []const u32) !void {
            if (s.phase != .verified or path.len > s.rows or s.last_only_run) return error.Qwen4StatePhase;
            for (path, 0..) |row_idx, i| {
                if (row_idx >= s.rows) return error.Qwen4KeepPath;
                if (i > 0 and row_idx <= path[i - 1]) return error.Qwen4KeepPath;
            }
            var compacted: [tree_meta.max_nodes]u32 = undefined;
            if (path.len > compacted.len) return error.Qwen4KeepPath;
            for (path, 0..) |row_idx, i| compacted[i] = s.tokens[s.base_pos + row_idx];
            const source = if (path.len == 0) @as(usize, 1) else @as(usize, path[path.len - 1]) + 2;
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + source * s.layout.state_bytes, s.layout.state_bytes);
            if (path.len > 0) @memcpy(s.tokens[s.base_pos..][0..path.len], compacted[0..path.len]);
            s.pos = s.base_pos + path.len;
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.tree = null;
            s.phase = .ready;
        }
        /// An interrupted forward rolls back to its untouched base; a failed base copy requires reset instead.
        pub fn abort(s: *Self) !void {
            if (!s.base_valid) return error.Qwen4StateMissingBase;
            s.poison();
            try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.layout.state_bytes);
            s.pos = s.base_pos;
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.tree = null;
            s.phase = .ready;
        }
    };
}
