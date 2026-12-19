//! One stream owns its KV prefix and recurrent frames; queue-ordered copies commit exactly the accepted row.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
const paged_layout_ = @import("kv_pages.zig");
pub fn State(comptime B: type) type {
    const Pages = @import("paged_pages.zig").Pages(B);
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
        pub const PagedView = struct {
            layout: paged_layout_.Page,
            arena: B.Buffer,
            table: B.Buffer,
            table_offset: usize,
            table_bytes: usize,
            page_bytes: u64,
            lane: usize,
        };
        const Phase = enum { empty, ready, working, verified, poisoned };
        a: std.mem.Allocator,
        backend: *B,
        c: *const cfg.Config,
        layout: layout_.Layout,
        buffer: B.Buffer,
        owns_buffer: bool = true,
        paged: ?struct { pages: *Pages, lane: usize } = null,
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
        /// Allocation alone queues no writes; reset initializes the frame after ownership has transferred.
        pub fn openWithLayout(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, layout: layout_.Layout, window: usize, budget: u64) !Self {
            if (layout.capacity == 0 or layout.capacity > c.context or layout.count == 0 or layout.count > cfg.max_layers) return error.Qwen4StateCapacity;
            const n = try layout.deviceBytes(window);
            if (try B.allocationBytes(n) > budget) return error.Qwen4StateBudget;
            const tokens = try a.alloc(u32, layout.capacity);
            errdefer a.free(tokens);
            return .{ .a = a, .backend = backend, .c = c, .layout = layout, .buffer = try backend.allocate(n), .tokens = tokens, .window = window, .bytes = n };
        }
        /// Allocate only recurrent and PLE frames when indexed-attention KV lives in the shared page pool.
        pub fn openPagedWithLayout(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, layout: layout_.Layout, window: usize, budget: u64, pages: *Pages, lane: usize) !Self {
            if (lane >= pages.leases.len or layout.count != c.layers) return error.Qwen4PagedLane;
            const normal = try layout_.Layout.of(c, layout.capacity);
            if (!std.meta.eql(normal, layout) or !std.meta.eql(layout, pages.state_layout) or pages.state_frames != window + 2) return error.Qwen4PagedLayout;
            const expected = try paged_layout_.Page.layout(c, pages.layout.page_tokens);
            if (!std.meta.eql(expected, pages.layout) or pages.most_pages < pages.pool_layout.pages(@intCast(layout.capacity))) return error.Qwen4PagedLayout;
            if (window == 0 or window > 128) return error.Qwen4Window;
            _ = budget; // state frames are charged to the pool's per-lane state pages.
            const frames = try std.math.mul(usize, window + 2, layout.state_bytes);
            const tokens = try a.alloc(u32, layout.capacity);
            errdefer a.free(tokens);
            return .{
                .a = a,
                .backend = backend,
                .c = c,
                .layout = layout,
                .buffer = pages.arena,
                .owns_buffer = false,
                .paged = .{ .pages = pages, .lane = lane },
                .tokens = tokens,
                .window = window,
                .bytes = frames,
            };
        }
        pub fn openWithPages(a: std.mem.Allocator, backend: *B, c: *const cfg.Config, layout: layout_.Layout, window: usize, budget: u64, pages: ?*Pages, lane: usize) !Self {
            return if (pages) |p| openPagedWithLayout(a, backend, c, layout, window, budget, p, lane) else openWithLayout(a, backend, c, layout, window, budget);
        }
        pub fn clearPagedLane(s: *Self) void {
            if (s.paged) |p| {
                p.pages.clearLane(p.lane);
                s.pos = 0;
                s.base_pos = 0;
                s.rows = 0;
                s.base_valid = false;
                s.phase = .ready;
            }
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
            if (s.owns_buffer) s.backend.release(s.buffer);
            s.a.free(s.tokens);
            s.* = undefined;
        }
        /// A failed queued write poisons this stream, while retaining every resource until a successful drain.
        pub fn poison(s: *Self) void {
            s.phase = .poisoned;
        }
        pub fn reset(s: *Self) !void {
            s.poison();
            if (s.paged) |p| {
                p.pages.clearLane(p.lane);
                try s.zeroFrames();
            } else {
                try s.backend.zero(s.buffer, s.layout.kv_bytes, s.bytes - s.layout.kv_bytes);
            }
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
            if (s.paged) |p| {
                const address = try p.pages.stateAddress(p.lane, slot, range);
                if (address.bytes != range.bytes) return error.Qwen4PagedStatePiece;
                return .{ .buffer = p.pages.arena, .offset = address.offset, .len = range.bytes };
            }
            const frame_base = s.layout.kv_bytes;
            return .{ .buffer = s.buffer, .offset = frame_base + slot * s.layout.state_bytes + range.offset, .len = range.bytes };
        }
        fn stateRanges(layer: layout_.Layer) [3]layout_.Range {
            return .{ layer.conv, layer.recurrent, layer.ple };
        }
        fn copyFrame(s: *Self, to: usize, from: usize) !void {
            if (s.paged == null) {
                try s.backend.copy(s.buffer, s.layout.kv_bytes + to * s.layout.state_bytes, s.buffer, s.layout.kv_bytes + from * s.layout.state_bytes, s.layout.state_bytes);
                return;
            }
            const p = s.paged.?;
            try s.backend.copy(p.pages.arena, try p.pages.stateFrameOffset(p.lane, to), p.pages.arena, try p.pages.stateFrameOffset(p.lane, from), s.layout.state_bytes);
        }
        fn zeroFrames(s: *Self) !void {
            if (s.paged == null) return error.Qwen4PagedStateMissing;
            const p = s.paged.?;
            const offset = try p.pages.stateFrameOffset(p.lane, 0);
            try s.backend.zero(p.pages.arena, offset, try std.math.mul(usize, s.window + 2, s.layout.state_bytes));
        }
        /// Copy the current recurrent frame to or from a packed immutable snapshot payload.
        pub fn copyCurrentState(s: *Self, dst: B.Buffer, dst_offset: usize, save: bool) !void {
            _ = try std.math.add(usize, dst_offset, s.layout.state_bytes);
            if (s.paged == null) {
                const source = s.layout.kv_bytes;
                if (save) try s.backend.copy(dst, dst_offset, s.buffer, source, s.layout.state_bytes) else try s.backend.copy(s.buffer, source, dst, dst_offset, s.layout.state_bytes);
                return;
            }
            const p = s.paged.?;
            const source = try p.pages.stateFrameOffset(p.lane, 0);
            if (save) try s.backend.copy(dst, dst_offset, p.pages.arena, source, s.layout.state_bytes) else try s.backend.copy(p.pages.arena, source, dst, dst_offset, s.layout.state_bytes);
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
            if (s.paged) |p| {
                const span = try p.pages.stateSpanAddress(p.lane, 2, range, s.rows, s.last_only_run);
                return .{ .buffer = p.pages.arena, .offset = span.offset, .len = span.bytes };
            }
            out.len = if (s.last_only_run) range.bytes else try std.math.add(usize, try std.math.mul(usize, s.rows - 1, s.layout.state_bytes), range.bytes);
            if (out.offset > s.bytes or out.len > s.bytes - out.offset) return error.Qwen4StateRange;
            return out;
        }
        pub fn kv(s: *const Self, range: layout_.Range) !View {
            if (s.paged != null) return error.Qwen4PagedKvNotContiguous;
            if (range.offset > s.layout.kv_bytes or range.bytes > s.layout.kv_bytes - range.offset) return error.Qwen4StateRange;
            return .{ .buffer = s.buffer, .offset = range.offset, .len = range.bytes };
        }
        pub fn kvPages(s: *const Self) ?PagedView {
            const p = s.paged orelse return null;
            const table = p.pages.tableView(p.lane);
            return .{
                .layout = p.pages.layout,
                .arena = p.pages.arena,
                .table = p.pages.tables,
                .table_offset = table.offset,
                .table_bytes = table.bytes,
                .page_bytes = p.pages.pool_layout.pageBytes(),
                .lane = p.lane,
            };
        }
        /// Reserve prefix rows before restoring a prompt checkpoint into this stream.
        pub fn prepareKvRestore(s: *Self, rows: usize) !void {
            if (rows > s.layout.capacity) return error.Qwen4StateCapacity;
            if (s.paged) |p| if (rows > 0) {
                p.pages.admit(p.lane, p.pages.pool_layout.pages(@intCast(rows)), 0) catch |err| {
                    if (err == error.LaneMemory and !p.pages.pool.quarantined.load(.acquire)) return error.Qwen4KvReservationRefused;
                    return if (p.pages.pool.quarantined.load(.acquire)) error.PoolQuarantined else err;
                };
                try p.pages.prepareWrite(p.lane, 0, rows);
            };
        }
        /// Copy a component's logical cache rows to or from a packed snapshot, crossing physical pages as needed.
        pub fn copyKvRows(
            s: *Self,
            dst: B.Buffer,
            dst_offset: usize,
            layer_index: usize,
            component: paged_layout_.Component,
            first_row: usize,
            rows: usize,
            save: bool,
        ) !void {
            if (layer_index >= s.layout.count) return error.Qwen4PagedLayer;
            const range = switch (component) {
                .key => s.layout.layers[layer_index].key,
                .value => s.layout.layers[layer_index].value,
                .index => s.layout.layers[layer_index].index,
                .pooled => s.layout.layers[layer_index].pooled,
            };
            const row_bytes = if (component == .key or component == .value)
                try std.math.mul(usize, try std.math.mul(usize, s.c.kv_heads, s.c.head_dim), 2)
            else
                try std.math.mul(usize, s.c.index_dim, 2);
            if (rows == 0) return;
            if (s.paged) |p| {
                const segment = switch (component) {
                    .key => p.pages.layout.component_layers[layer_index].key,
                    .value => p.pages.layout.component_layers[layer_index].value,
                    .index => p.pages.layout.component_layers[layer_index].index,
                    .pooled => p.pages.layout.component_layers[layer_index].pooled,
                };
                const covered = try std.math.mul(usize, segment.rows, p.pages.most_pages);
                if (segment.rows == 0 or first_row > std.math.maxInt(usize) - rows or first_row + rows > covered) return error.Qwen4PagedUncovered;
                var done: usize = 0;
                while (done < rows) {
                    const logical_row = first_row + done;
                    const address = try p.pages.address(p.lane, layer_index, component, logical_row);
                    const run = @min(rows - done, segment.rows - logical_row % segment.rows);
                    const bytes = try std.math.mul(usize, run, row_bytes);
                    const packed_offset = try std.math.add(usize, dst_offset, try std.math.mul(usize, done, row_bytes));
                    if (save) {
                        try s.backend.copy(dst, packed_offset, p.pages.arena, address.offset, bytes);
                    } else {
                        try s.backend.copy(p.pages.arena, address.offset, dst, packed_offset, bytes);
                    }
                    done += run;
                }
            } else {
                if (row_bytes == 0 or range.bytes == 0 or first_row > range.bytes / row_bytes or rows > range.bytes / row_bytes - first_row) return error.Qwen4StateRange;
                const bytes = try std.math.mul(usize, rows, row_bytes);
                const source_offset = try std.math.add(usize, range.offset, try std.math.mul(usize, first_row, row_bytes));
                if (save) {
                    try s.backend.copy(dst, dst_offset, s.buffer, source_offset, bytes);
                } else {
                    try s.backend.copy(s.buffer, source_offset, dst, dst_offset, bytes);
                }
            }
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
            if (s.paged) |p| try p.pages.prepareWrite(p.lane, s.pos, rows);
            try s.copyFrame(1, 0);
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
            try s.copyFrame(0, source);
            s.pos = s.base_pos + count;
            if (s.paged) |p| p.pages.trim(p.lane, s.pos);
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.phase = .ready;
        }
        /// An interrupted forward rolls back to its untouched base; a failed base copy requires reset instead.
        pub fn abort(s: *Self) !void {
            if (!s.base_valid) return error.Qwen4StateMissingBase;
            s.poison();
            try s.copyFrame(0, 1);
            s.pos = s.base_pos;
            if (s.paged) |p| p.pages.trim(p.lane, s.pos);
            s.rows = 0;
            s.base_valid = false;
            s.last_only_run = false;
            s.phase = .ready;
        }
    };
}
