//! One stream owns its KV prefix and recurrent frames; queue-ordered copies commit exactly the accepted row.
const std = @import("std");
const cfg = @import("config.zig");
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
        const Phase = enum { empty, ready, working, verified, poisoned, released };
        /// CUDA commits an accepted row by index because its kernels only write the working frames.
        const supports_flip = @hasDecl(B, "frames_flip");
        const Cursor = struct { at: usize = 0, first: usize = 2, enabled: bool = B.frames_flip };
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
        vision: ?Vision = null,
        recorded: [cfg.max_layers]bool = @splat(false),
        cursor: if (supports_flip) Cursor else void = if (supports_flip) .{} else {},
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
            s.releaseIdleDrained();
            s.* = undefined;
        }
        pub fn releaseIdleDrained(s: *Self) void {
            if (s.isReleased()) return;
            s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.buffer = undefined;
            s.tokens = &.{};
            s.pos = 0;
            s.base_pos = 0;
            s.rows = 0;
            s.phase = .released;
            s.base_valid = false;
            s.vision = null;
        }
        pub fn isReleased(s: *const Self) bool {
            return s.phase == .released;
        }
        pub fn restoreIdle(s: *Self) !void {
            if (!s.isReleased()) return;
            const tokens = try s.a.alloc(u32, s.layout.capacity);
            errdefer s.a.free(tokens);
            const buffer = try s.backend.allocate(s.bytes);
            s.tokens = tokens;
            s.buffer = buffer;
            s.phase = .empty;
        }
        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.phase = .poisoned;
        }
        pub fn reset(s: *Self) !void {
            s.poison();
            try s.backend.zero(s.buffer, s.layout.kv_bytes, s.bytes - s.layout.kv_bytes);
            if (supports_flip) s.cursor = .{ .enabled = s.cursor.enabled };
            s.pos = 0;
            s.base_pos = 0;
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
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
            return s.frame(if (supports_flip) s.cursor.at else 0, range);
        }
        /// A flipping stream's committed frame is its own base: no forward writes it.
        pub fn base(s: *const Self, range: layout_.Range) !View {
            return s.frame(if (supports_flip and s.cursor.enabled) s.cursor.at else 1, range);
        }
        /// Where the committed frame starts in `buffer`; a snapshot saves and restores these `state_bytes`.
        pub fn committed(s: *const Self) usize {
            return s.layout.kv_bytes + (if (supports_flip) s.cursor.at else @as(usize, 0)) * s.layout.state_bytes;
        }
        pub fn row(s: *const Self, index: usize, range: layout_.Range) !View {
            if ((s.phase != .working and s.phase != .verified) or index >= s.rows) return error.Qwen4StateRow;
            const first = if (supports_flip) s.cursor.first else @as(usize, 2);
            return s.frame(if (s.last_only_run) first else index + first, range);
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
            if (supports_flip and s.cursor.enabled) {
                // Take a run of frames beside the committed one; move it only if neither side fits.
                const n = if (last_only) 1 else rows;
                if (n <= s.window + 1 - s.cursor.at) {
                    s.cursor.first = s.cursor.at + 1;
                } else if (n <= s.cursor.at) {
                    s.cursor.first = 0;
                } else {
                    try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.committed(), s.layout.state_bytes);
                    s.cursor.at = 0;
                    s.cursor.first = 1;
                }
            } else try s.backend.copy(s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.buffer, s.layout.kv_bytes, s.layout.state_bytes);
            s.base_pos = s.pos;
            s.rows = rows;
            s.base_valid = true;
            s.last_only_run = last_only;
            s.recorded = @splat(false);
            s.phase = .working;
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
            if (supports_flip and s.cursor.enabled) {
                if (count != 0) s.cursor.at = if (s.last_only_run) s.cursor.first else s.cursor.first + count - 1;
            } else try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + source * s.layout.state_bytes, s.layout.state_bytes);
            s.pos = s.base_pos + count;
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.phase = .ready;
        }
        /// An interrupted forward rolls back to its untouched base; a failed base copy requires reset instead.
        pub fn abort(s: *Self) !void {
            if (!s.base_valid) return error.Qwen4StateMissingBase;
            s.poison();
            if (!(supports_flip and s.cursor.enabled)) try s.backend.copy(s.buffer, s.layout.kv_bytes, s.buffer, s.layout.kv_bytes + s.layout.state_bytes, s.layout.state_bytes);
            s.pos = s.base_pos;
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.phase = .ready;
        }
    };
}
