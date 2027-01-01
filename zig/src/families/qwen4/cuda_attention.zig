//! Geometry-aware launches reuse Flash Next's maintained QSA kernels, without changing their arithmetic or images.
const std = @import("std");
const cfg = @import("config.zig");
const wo = @import("core").weight_only;
pub const Geometry = struct {
    heads: usize,
    kv: usize,
    index_heads: usize,
    index_dim: usize,
    rotary: usize,
    ratio: usize,
    top: usize,
    pub fn of(c: *const cfg.Config, p: *cfg.Problem) !Geometry {
        if (c.head_dim != 256) return p.reject("head_dim");
        if (c.heads / c.kv_heads > 16) return p.reject("num_key_value_heads");
        if (c.index_dim != 128) return p.reject("indexer_head_dim");
        if (c.index_heads > 8) return p.reject("indexer_n_heads");
        if (c.index_ratio > 1024) return p.reject("indexer_compress_ratio");
        const out: Geometry = .{ .heads = c.heads, .kv = c.kv_heads, .index_heads = c.index_heads, .index_dim = c.index_dim, .rotary = c.rotary, .ratio = c.index_ratio, .top = c.index_budget / c.index_ratio };
        try out.validate();
        return out;
    }
    pub fn validate(g: Geometry) !void {
        if (g.heads == 0 or g.kv == 0 or g.heads % g.kv != 0 or g.heads / g.kv > 16 or g.index_heads == 0 or g.index_heads > 8 or g.index_dim != 128 or g.rotary > 128 or g.rotary % 2 != 0 or g.ratio == 0 or g.ratio > 1024 or g.top == 0) return error.Qwen4AttentionShape;
        if (g.heads > std.math.maxInt(c_int) / 512 or g.kv > std.math.maxInt(c_int) / 256) return error.Qwen4AttentionShape;
        _ = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
    pub fn projectionWidth(g: Geometry) usize {
        return 2 * (g.heads + g.kv) * 256 + (g.index_heads + 1) * g.index_dim;
    }
    fn inputWidth(g: Geometry, cache_only: bool) usize {
        return if (cache_only) g.projectionWidth() - 512 * g.heads else g.projectionWidth();
    }
    pub fn ids(g: Geometry) !usize {
        return std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
};
pub const Call = struct {
    rows: usize,
    start: usize,
    capacity: usize,
    eps: f32,
    gate: bool = true,
    cache_only: bool = false,
    phase_scratch: bool = false,
    retain_scratch: bool = false,
};
/// flashnext_attn.cu's page table, in bf16 elements and token rows per page.
pub const Pg = extern struct { pt: u64 = 0, ps: i64 = 0, ptok: c_int = 0 };
const shared: u32 = (16 + 32) * (256 + 8) * 2 + 16 * (32 + 8) * 2;
pub const Sizes = struct { bytes: [23]usize, score_stride: usize, chunks: usize, sparse: bool };
fn mul(values: []const usize) !usize {
    var n: usize = 1;
    for (values) |v| n = try std.math.mul(usize, n, v);
    return n;
}
pub fn sizes(g: Geometry, p: Call) !Sizes {
    return sized(g, p, true);
}
/// Metal retains its existing capacity-sized buffers and unconditional selection dispatch.
pub fn capacitySizes(g: Geometry, p: Call) !Sizes {
    return sized(g, p, false);
}
fn sized(g: Geometry, p: Call, live_context: bool) !Sizes {
    try g.validate();
    if (p.rows == 0 or p.rows > 8192 or p.capacity == 0 or p.start > p.capacity or p.rows > p.capacity - p.start or p.capacity > std.math.maxInt(c_int) or !std.math.isFinite(p.eps) or p.eps <= 0) return error.Qwen4AttentionShape;
    const live = if (live_context) p.start + p.rows else p.capacity;
    const stride = @max(@as(usize, 1), live / g.ratio);
    if (try mul(&.{ p.rows, g.projectionWidth() }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    if (try mul(&.{ p.rows, g.heads, 256 }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const limit = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio - 1);
    const sparse = !live_context or live > limit;
    const chunks = (try std.math.add(usize, @min(live, limit), 511)) / 512;
    const idw = try g.ids();
    if (idw > std.math.maxInt(c_int) or g.projectionWidth() > std.math.maxInt(c_int) or g.top > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const query = try mul(&.{ p.rows, g.heads, 256, 2 });
    const key = try mul(&.{ p.capacity, g.kv, 256, 2 });
    const part = try mul(&.{ p.rows, g.heads, chunks, 4 });
    return .{ .score_stride = stride, .chunks = chunks, .sparse = sparse, .bytes = .{
        try mul(&.{ p.rows, g.inputWidth(p.cache_only), 2 }), 4,                                    1024,                          1024,                                                 g.index_dim * 4,                           g.index_dim * 4,                                                          @max(@as(usize, 4), g.rotary * 2),
        query,                                                key,                                  key,                           try mul(&.{ p.rows, g.index_heads, g.index_dim, 2 }), try mul(&.{ p.capacity, g.index_dim, 2 }), @max(@as(usize, 2), try mul(&.{ p.capacity / g.ratio, g.index_dim, 2 })), if (sparse) try mul(&.{ p.rows, stride, 4 }) else 4,
        if (sparse) try mul(&.{ p.rows, idw, 4 }) else 4,     if (sparse) p.rows * 4 else 4,        if (sparse) p.rows * 4 else 4, try std.math.mul(usize, part, 256),                   part,                                      part,                                                                     query,
        query,                                                try mul(&.{ p.rows, g.heads, 8, 4 }),
    } };
}

pub const PageRange = struct { offset: usize, len: usize };

/// Required bytes for K, V, raw index rows and pooled index rows in one physical page.
pub fn pagedCacheSegmentBytes(g: Geometry, page_tokens: usize) ![4]usize {
    try g.validate();
    if (page_tokens == 0 or page_tokens % g.ratio != 0) return error.Qwen4AttentionPages;
    const kv_row_bytes = try mul(&.{ g.kv, 256, 2 });
    const index_row_bytes = try mul(&.{ g.index_dim, 2 });
    return .{
        try mul(&.{ page_tokens, kv_row_bytes }),
        try mul(&.{ page_tokens, kv_row_bytes }),
        try mul(&.{ page_tokens, index_row_bytes }),
        try mul(&.{ page_tokens / g.ratio, index_row_bytes }),
    };
}

/// Check the complete-page arena and the four non-overlapping component extents before launch.
pub fn validatePagedCacheRanges(
    g: Geometry,
    page_tokens: usize,
    page_bytes: usize,
    arena_bytes: usize,
    ranges: [4]PageRange,
) !void {
    if (page_bytes == 0 or arena_bytes < page_bytes or arena_bytes % page_bytes != 0) return error.Qwen4AttentionPages;
    const required = try pagedCacheSegmentBytes(g, page_tokens);
    for (ranges, required) |range, need| {
        if (range.offset > page_bytes or range.len != need or range.len > page_bytes - range.offset) return error.Qwen4AttentionPages;
    }
    for (ranges, 0..) |x, i| for (ranges[0..i]) |y| {
        if (x.offset <= y.offset) {
            if (y.offset - x.offset < x.len) return error.Qwen4AttentionAlias;
        } else if (x.offset - y.offset < y.len) return error.Qwen4AttentionAlias;
    };
}

pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: *const cuda.DeviceBuffer, offset: usize = 0, len: usize };
        pub const names = [_][:0]const u8{ "fn_attn_prep", "fn_qsa_pool", "fn_qsa_scores", "fn_qsa_select", "fn_attn_chunks_one", "fn_attn_merge", "fn_attn_gate" };
        attention: cuda.Module,
        batch: cuda.Module,
        f: [names.len]cuda.Function = undefined,
        prep_paged: ?cuda.Function = null,
        pool_paged: ?cuda.Function = null,
        scores_paged: ?cuda.Function = null,
        chunks_one_paged: ?cuda.Function = null,
        pub fn load(d: *const cuda.Driver, attention: []const u8, batch: []const u8) !Self {
            return loadWithPaging(d, attention, batch, false);
        }
        pub fn loadWithPaging(d: *const cuda.Driver, attention: []const u8, batch: []const u8, enable_paged: bool) !Self {
            var a = try cuda.Module.load(d, attention);
            errdefer a.unload();
            var b = try cuda.Module.load(d, batch);
            errdefer b.unload();
            var out: Self = .{ .attention = a, .batch = b };
            const threads = [_]usize{ 256, 128, 256, 1024, 128, 256, 256 };
            for (names, threads, 0..) |name, n, i| {
                out.f[i] = try (if (i == 3) b else a).function(name);
                if (try out.f[i].attribute(.max_threads_per_block) < n) return error.Qwen4AttentionThreads;
            }
            try out.f[4].allowDynamicShared(shared);
            if (enable_paged) {
                out.prep_paged = try out.attention.function("fn_attn_prep_paged");
                out.pool_paged = try out.attention.function("fn_qsa_pool_paged");
                out.scores_paged = try out.attention.function("fn_qsa_scores_paged");
                out.chunks_one_paged = try out.attention.function("fn_attn_chunks_one_paged");
                if (try out.prep_paged.?.attribute(.max_threads_per_block) < 256 or
                    try out.pool_paged.?.attribute(.max_threads_per_block) < 128 or
                    try out.scores_paged.?.attribute(.max_threads_per_block) < 256 or
                    try out.chunks_one_paged.?.attribute(.max_threads_per_block) < 128) return error.Qwen4AttentionThreads;
                try out.chunks_one_paged.?.allowDynamicShared(shared);
            }
            return out;
        }
        pub fn close(k: *Self, s: cuda.Stream) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            try s.synchronize();
            k.batch.unload();
            k.attention.unload();
            k.* = undefined;
        }
        fn go(k: *const Self, s: cuda.Stream, index: usize, grid: [3]usize, threads: u32, args: *cuda.Args) !void {
            try cuda.launch.launch(k.f[index], .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = if (index == 4) shared else 0 }, s, args);
        }
        fn goPaged(_: *const Self, s: cuda.Stream, f: cuda.Function, grid: [3]usize, threads: u32, args: *cuda.Args, dynamic: bool) !void {
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = if (dynamic) shared else 0 }, s, args);
        }
        fn ints(a: *cuda.Args, values: []const usize) void {
            for (values) |v| a.add(@as(c_int, @intCast(v)));
        }
        fn ptrs(a: *cuda.Args, pointers: []const u64) void {
            for (pointers) |v| a.add(v);
        }
        pub fn encode(k: *const Self, s: cuda.Stream, g: Geometry, p: Call, views: [23]View, pg: ?Pg) !void {
            if (pg != null and p.cache_only) return error.Qwen4PagedCacheOnlyUnsupported;
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            const z = try sizes(g, p);
            const scratch = @import("cuda_scratch.zig");
            const planned = try scratch.layout(z, p);
            if (pg) |page| {
                if (g.index_heads != 4) return error.Qwen4PagedHeadGeometry;
                if (page.pt == 0 or page.pt % 4 != 0 or page.ps <= 0 or page.ptok <= 0 or @as(usize, @intCast(page.ptok)) % g.ratio != 0) return error.Qwen4AttentionPages;
                const bytes = try std.math.mul(usize, @intCast(page.ps), 2);
                if (views[8].buffer.ptr != views[9].buffer.ptr or views[8].buffer.ptr != views[11].buffer.ptr or views[8].buffer.ptr != views[12].buffer.ptr) return error.Qwen4AttentionPages;
                const indices = [_]usize{ 8, 9, 11, 12 };
                var cache_ranges: [4]PageRange = undefined;
                for (indices, 0..) |index, i| cache_ranges[i] = .{ .offset = views[index].offset, .len = views[index].len };
                try validatePagedCacheRanges(g, @intCast(page.ptok), bytes, views[8].buffer.len, cache_ranges);
            }
            var pointers: [23]u64 = undefined;
            var ranges: [23]wo.Range = undefined;
            for (views, z.bytes, 0..) |v, need, i| {
                if (p.phase_scratch and !scratch.active(i, z, p)) {
                    pointers[i] = 0;
                    ranges[i] = .{ .address = 0, .len = 0 };
                    continue;
                }
                if (v.buffer.d != s.d) return error.Qwen4AttentionContext;
                const cache = i == 8 or i == 9 or i == 11 or i == 12;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset or (pg == null or !cache) and v.len < need) return error.Qwen4AttentionBuffer;
                const ptr = try std.math.add(usize, @intCast(v.buffer.ptr), v.offset);
                const align_to: usize = if (i >= 7 and i <= 12) 16 else if (i == 17) 8 else if (i == 0 or i == 20 or i == 21) 2 else 4;
                if (ptr == 0 or ptr % align_to != 0) return error.Qwen4AttentionAlignment;
                _ = try std.math.add(usize, ptr, v.len);
                ranges[i] = .{ .address = ptr, .len = v.len };
                pointers[i] = ptr;
            }
            for (7..23) |i| for (0..i) |j| {
                if (p.phase_scratch) {
                    if (!scratch.active(i, z, p) or !scratch.active(j, z, p)) continue;
                    if (scratch.slot(i)) |a_slot| if (scratch.slot(j)) |b_slot| {
                        if (!planned.requests[a_slot].intersects(planned.requests[b_slot])) continue;
                    };
                }
                const x = ranges[i];
                const y = ranges[j];
                if (if (x.address <= y.address) y.address - x.address < x.len else x.address - y.address < y.len) return error.Qwen4AttentionAlias;
            };
            var a: cuda.Args = .{};
            ptrs(&a, &.{ pointers[0], pointers[1], pointers[2], pointers[3], pointers[4], pointers[6], pointers[7], pointers[8], pointers[9], pointers[10], pointers[11] });
            a.add(p.eps);
            const heads = if (p.cache_only) 0 else g.heads;
            ints(&a, &.{ g.inputWidth(p.cache_only), heads, g.kv, g.index_heads, g.index_dim, g.rotary / 2 });
            if (pg) |page| {
                a.add(page);
                try k.goPaged(s, k.prep_paged orelse return error.Qwen4PagedKernelsUnavailable, .{ p.rows, heads + g.kv + g.index_heads + 1, 1 }, 256, &a, false);
            } else try k.go(s, 0, .{ p.rows, heads + g.kv + g.index_heads + 1, 1 }, 256, &a);
            a = .{};
            ptrs(&a, &.{ pointers[11], pointers[12], pointers[1], pointers[5], pointers[6] });
            a.add(p.eps);
            ints(&a, &.{ p.rows, g.index_dim, g.rotary / 2, g.ratio });
            if (pg) |page| {
                a.add(page);
                try k.goPaged(s, k.pool_paged orelse return error.Qwen4PagedKernelsUnavailable, .{ p.rows / g.ratio + 2, 1, 1 }, 128, &a, false);
            } else try k.go(s, 1, .{ p.rows / g.ratio + 2, 1, 1 }, 128, &a);
            if (p.cache_only) return;
            if (z.sparse) {
                a = .{};
                ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13] });
                if (pg) |page| {
                    ints(&a, &.{ z.score_stride, g.ratio, g.top, p.rows });
                    a.add(page);
                    try k.goPaged(s, k.scores_paged orelse return error.Qwen4PagedKernelsUnavailable, .{ (p.rows + 7) / 8, (z.score_stride + 255) / 256, 1 }, 256, &a, false);
                } else {
                    ints(&a, &.{ z.score_stride, g.index_heads, g.ratio, g.top });
                    try k.go(s, 2, .{ p.rows, (z.score_stride + 63) / 64, 1 }, 256, &a);
                }
                a = .{};
                ptrs(&a, &.{ pointers[13], pointers[1], pointers[14], pointers[15], pointers[16] });
                ints(&a, &.{ z.score_stride, try g.ids(), g.top, g.ratio });
                try k.go(s, 3, .{ p.rows, 1, 1 }, 1024, &a);
            }
            a = .{};
            ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], pointers[1], pointers[17], pointers[18], pointers[19], pointers[14], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, 512, z.chunks });
            a.add(@as(f32, 0.0625));
            ints(&a, &.{ try g.ids(), @intFromBool(z.sparse) });
            if (pg) |page| {
                a.add(page);
                try k.goPaged(s, k.chunks_one_paged orelse return error.Qwen4PagedKernelsUnavailable, .{ p.rows, g.kv, z.chunks }, 128, &a, true);
            } else try k.go(s, 4, .{ p.rows, g.kv, z.chunks }, 128, &a);
            a = .{};
            ptrs(&a, &.{ pointers[17], pointers[18], pointers[19], pointers[1], pointers[20], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, 512, z.chunks, @intFromBool(z.sparse) });
            try k.go(s, 5, .{ p.rows, g.heads, 1 }, 256, &a);
            if (!p.gate) return;
            a = .{};
            ptrs(&a, &.{ pointers[20], pointers[0], pointers[21], pointers[22] });
            ints(&a, &.{ g.projectionWidth(), g.heads });
            try k.go(s, 6, .{ p.rows, (g.heads * 256 + 255) / 256, 1 }, 256, &a);
        }
    };
}

pub fn traceIndexed(g: anytype, layer: usize, geometry: Geometry, p: Call, z: Sizes, base_pos: usize, rows: usize, out_width: usize, views: anytype) !void {
    try g.note(layer, "self_attn", "rotary_frequencies", views[6], 1, @max(@as(usize, 1), g.c.rotary / 2), .f32, 0);
    try g.note(layer, "self_attn", "position_base", views[1], 1, 1, .i32, 0);
    try g.note(layer, "self_attn", "query", views[7], rows, g.c.heads * 256, .bf16, base_pos);
    var key = views[8];
    key.offset += base_pos * g.c.kv_heads * 256 * 2;
    try g.note(layer, "self_attn", "key", key, rows, g.c.kv_heads * 256, .bf16, base_pos);
    var value = views[9];
    value.offset += base_pos * g.c.kv_heads * 256 * 2;
    try g.note(layer, "self_attn", "value", value, rows, g.c.kv_heads * 256, .bf16, base_pos);
    try g.note(layer, "self_attn", "index_query", views[10], rows, g.c.index_heads * g.c.index_dim, .bf16, base_pos);
    const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
    for (0..plan.pool_count) |i| {
        var pooled = views[12];
        pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
        try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
    }
    const id_width = try geometry.ids();
    for (0..rows) |r| {
        const position = base_pos + r;
        var index_key = views[11];
        index_key.offset += position * g.c.index_dim * 2;
        try g.note(layer, "self_attn", "index_key", index_key, 1, g.c.index_dim, .bf16, position);
    }
    for (0..rows) |r| if (plan.needs_scores and plan.sparse[r] != 0) {
        const position = base_pos + r;
        var scores = views[13];
        scores.offset += r * z.score_stride * 4;
        try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, position);
        var ids = views[14];
        ids.offset += r * id_width * 4;
        try g.note(layer, "self_attn", "selected_ids", ids, 1, @intCast(plan.keys[r]), .i32, position);
    };
    try g.note(layer, "self_attn", "parts_output", views[17], rows, g.c.heads * z.chunks * 256, .f32, base_pos);
    try g.note(layer, "self_attn", "parts_max", views[18], rows, g.c.heads * z.chunks, .f32, base_pos);
    try g.note(layer, "self_attn", "parts_denominator", views[19], rows, g.c.heads * z.chunks, .f32, base_pos);
    try g.note(layer, "self_attn", "attention", views[20], rows, out_width, .bf16, base_pos);
}

test "Qwen4 paged CUDA cache ranges require complete, exact and disjoint page segments" {
    const t = std.testing;
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &problem);
    defer c.deinit();
    const g = try Geometry.of(&c, &problem);
    const required = try pagedCacheSegmentBytes(g, 16);
    var ranges: [4]PageRange = undefined;
    var end: usize = 0;
    for (required, 0..) |bytes, i| {
        end = std.mem.alignForward(usize, end, 16);
        ranges[i] = .{ .offset = end, .len = bytes };
        end += bytes;
    }
    const page_bytes = std.mem.alignForward(usize, end, 16);
    try validatePagedCacheRanges(g, 16, page_bytes, page_bytes * 2, ranges);
    try t.expectError(error.Qwen4AttentionPages, validatePagedCacheRanges(g, 16, page_bytes, page_bytes * 2 - 1, ranges));

    var malformed = ranges;
    malformed[2].len -= 1;
    try t.expectError(error.Qwen4AttentionPages, validatePagedCacheRanges(g, 16, page_bytes, page_bytes, malformed));
    malformed = ranges;
    malformed[1].offset = malformed[0].offset;
    try t.expectError(error.Qwen4AttentionAlias, validatePagedCacheRanges(g, 16, page_bytes, page_bytes, malformed));
}
