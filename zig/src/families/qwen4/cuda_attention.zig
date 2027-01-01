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
pub fn Kernels(comptime cuda: type) type {
    return struct {
        const Self = @This();
        pub const View = struct { buffer: *const cuda.DeviceBuffer, offset: usize = 0, len: usize };
        pub const names = [_][:0]const u8{ "fn_attn_prep", "fn_qsa_pool", "fn_qsa_scores", "fn_qsa_select", "fn_attn_chunks_one", "fn_attn_merge", "fn_attn_gate" };
        pub const QsaInt8 = struct {
            const slice_rows: usize = 8;
            const max_rows: usize = 8192;
            mod: cuda.Module,
            pool: cuda.Function,
            scores_r1: cuda.Function,
            scores_r8: cuda.Function,
            scores_gen: cuda.Function,
            compact: cuda.Function,
            rescore: cuda.Function,
            finalize: cuda.Function,
            scratch: ?cuda.DeviceBuffer = null,
            scratch_nb: usize = 0,

            fn alignUp(n: usize, a: usize) usize {
                return (n + a - 1) & ~(a - 1);
            }
            fn layout(nb: usize) struct { cand_ids: usize, cand_sc: usize, cand_n: usize, row_nf: usize, total: usize } {
                const cand_sc = alignUp(slice_rows * nb * 4, 256);
                const cand_n = alignUp(cand_sc + slice_rows * nb * 4, 256);
                const row_nf = alignUp(cand_n + slice_rows * 4, 256);
                return .{ .cand_ids = 0, .cand_sc = cand_sc, .cand_n = cand_n, .row_nf = row_nf, .total = alignUp(row_nf + max_rows * 4, 256) };
            }
            fn load(d: *const cuda.Driver) !QsaInt8 {
                var mod = try cuda.Module.load(d, cuda.kernels.flashnext_qsa_int8);
                errdefer mod.unload();
                return .{
                    .mod = mod,
                    .pool = try mod.function("fn_qsa_pool_int8"),
                    .scores_r1 = try mod.function("fn_qsa_int8_scores_r1"),
                    .scores_r8 = try mod.function("fn_qsa_int8_scores_r8"),
                    .scores_gen = try mod.function("fn_qsa_int8_scores_gen"),
                    .compact = try mod.function("fn_qsa_int8_compact"),
                    .rescore = try mod.function("fn_qsa_int8_rescore"),
                    .finalize = try mod.function("fn_qsa_int8_finalize"),
                };
            }
            fn deinit(q: *QsaInt8) void {
                if (q.scratch) |*b| b.free();
                q.scratch = null;
                q.scratch_nb = 0;
                q.mod.unload();
            }
        };
        attention: cuda.Module,
        batch: cuda.Module,
        f: [names.len]cuda.Function = undefined,
        qsa_i8: ?QsaInt8 = null,
        pub fn load(d: *const cuda.Driver, attention: []const u8, batch: []const u8) !Self {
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
            if (comptime @hasDecl(cuda, "kernels")) {
                const on = @import("sys").environment.read(bool, "TF_FLASHNEXT_QSA_INT8", false) catch false;
                const cap = if (on) (d.currentCapability() catch 0) else 0;
                if (on and cap >= 80 and cuda.kernels.flashnext_qsa_int8.len > 0) {
                    out.qsa_i8 = try QsaInt8.load(d);
                }
            }
            return out;
        }
        pub fn deinitQsaInt8(k: *Self) void {
            if (k.qsa_i8) |*q| q.deinit();
            k.qsa_i8 = null;
        }
        pub fn reserveQsaInt8(k: *Self, s: cuda.Stream, nb: usize) !bool {
            if (comptime !@hasDecl(cuda, "kernels")) return false;
            const q = if (k.qsa_i8) |*qi| qi else return false;
            const need = @max(@as(usize, 1), nb);
            if (q.scratch != null and q.scratch_nb >= need) return false;
            try s.synchronize();
            if (q.scratch) |*b| b.free();
            q.scratch = null;
            q.scratch_nb = 0;
            const lay = QsaInt8.layout(need);
            var buf = try cuda.DeviceBuffer.alloc(s.d, lay.total);
            errdefer buf.free();
            try buf.fill8(0, s.handle);
            q.scratch = buf;
            q.scratch_nb = need;
            return true;
        }
        pub fn close(k: *Self, s: cuda.Stream) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            try s.synchronize();
            k.deinitQsaInt8();
            k.batch.unload();
            k.attention.unload();
            k.* = undefined;
        }
        fn go(k: *const Self, s: cuda.Stream, index: usize, grid: [3]usize, threads: u32, args: *cuda.Args) !void {
            try cuda.launch.launch(k.f[index], .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = if (index == 4) shared else 0 }, s, args);
        }
        fn ints(a: *cuda.Args, values: []const usize) void {
            for (values) |v| a.add(@as(c_int, @intCast(v)));
        }
        fn ptrs(a: *cuda.Args, pointers: []const u64) void {
            for (pointers) |v| a.add(v);
        }
        pub fn encode(k: *const Self, s: cuda.Stream, g: Geometry, p: Call, views: [23]View) !void {
            if (s.d != k.attention.d) return error.Qwen4AttentionContext;
            const z = try sizes(g, p);
            const scratch = @import("cuda_scratch.zig");
            const planned = try scratch.layout(z, p);
            var pointers: [23]u64 = undefined;
            var ranges: [23]wo.Range = undefined;
            for (views, z.bytes, 0..) |v, need, i| {
                if (p.phase_scratch and !scratch.active(i, z, p)) {
                    pointers[i] = 0;
                    ranges[i] = .{ .address = 0, .len = 0 };
                    continue;
                }
                if (v.buffer.d != s.d) return error.Qwen4AttentionContext;
                if (v.offset > v.buffer.len or v.len > v.buffer.len - v.offset or v.len < need) return error.Qwen4AttentionBuffer;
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
            // With zero query heads, fn_attn_prep reads [K, V, index] and writes the same cache rows.
            const heads = if (p.cache_only) 0 else g.heads;
            ints(&a, &.{ g.inputWidth(p.cache_only), heads, g.kv, g.index_heads, g.index_dim, g.rotary / 2 });
            try k.go(s, 0, .{ p.rows, heads + g.kv + g.index_heads + 1, 1 }, 256, &a);
            if (k.qsa_i8 != null and !p.retain_scratch) {
                const qi = &k.qsa_i8.?;
                a = .{};
                ptrs(&a, &.{ pointers[11], pointers[12], pointers[1], pointers[5], pointers[6] });
                a.add(p.eps);
                ints(&a, &.{ p.rows, g.rotary / 2, g.ratio });
                try cuda.launch.launch(qi.pool, .{ .grid = .{ .x = @intCast(p.rows / g.ratio + 2) }, .block = .{ .x = 128 }, .shared = 0 }, s, &a);
                if (p.cache_only) return;
                if (z.sparse) {
                    const sb = qi.scratch orelse return error.Qwen4AttentionBuffer;
                    if (z.score_stride > qi.scratch_nb) return error.Qwen4AttentionBuffer;
                    const lay = QsaInt8.layout(qi.scratch_nb);
                    const cand_ids = sb.ptr + lay.cand_ids;
                    const cand_sc = sb.ptr + lay.cand_sc;
                    const cand_n = sb.ptr + lay.cand_n;
                    const row_nf = sb.ptr + lay.row_nf;
                    const idw = try g.ids();
                    a = .{};
                    ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13], row_nf });
                    if (g.index_heads == 4) {
                        ints(&a, &.{ z.score_stride, g.ratio, g.top, p.rows });
                        if (p.rows == 1) {
                            try cuda.launch.launch(qi.scores_r1, .{ .grid = .{ .x = 1, .y = @intCast((z.score_stride + 127) / 128) }, .block = .{ .x = 256 }, .shared = 0 }, s, &a);
                        } else {
                            try cuda.launch.launch(qi.scores_r8, .{ .grid = .{ .x = @intCast((p.rows + 7) / 8), .y = @intCast((z.score_stride + 255) / 256) }, .block = .{ .x = 256 }, .shared = 0 }, s, &a);
                        }
                    } else {
                        ints(&a, &.{ z.score_stride, g.index_heads, g.ratio, g.top, p.rows });
                        try cuda.launch.launch(qi.scores_gen, .{ .grid = .{ .x = @intCast(p.rows), .y = @intCast((z.score_stride + 127) / 128) }, .block = .{ .x = 256 }, .shared = 0 }, s, &a);
                    }
                    const rctas: u32 = @min(@as(u32, 256), @max(@as(u32, 1), @as(u32, @intCast(((z.score_stride + 63) / 64) * 8))));
                    var r0: usize = 0;
                    while (r0 < p.rows) : (r0 += QsaInt8.slice_rows) {
                        const sm: u32 = @intCast(@min(QsaInt8.slice_rows, p.rows - r0));
                        a = .{};
                        ptrs(&a, &.{ pointers[13], pointers[1], row_nf, cand_ids, cand_n, pointers[15], pointers[16] });
                        ints(&a, &.{ z.score_stride, g.top, g.ratio, r0 });
                        try cuda.launch.launch(qi.compact, .{ .grid = .{ .x = sm }, .block = .{ .x = 1024 }, .shared = 0 }, s, &a);
                        a = .{};
                        ptrs(&a, &.{ pointers[10], pointers[11], pointers[5], pointers[6] });
                        a.add(p.eps);
                        ptrs(&a, &.{ cand_ids, cand_n, cand_sc });
                        ints(&a, &.{ z.score_stride, g.index_heads, g.rotary / 2, g.ratio, r0 });
                        try cuda.launch.launch(qi.rescore, .{ .grid = .{ .x = sm, .y = rctas }, .block = .{ .x = 128 }, .shared = 0 }, s, &a);
                        a = .{};
                        ptrs(&a, &.{ pointers[13], cand_ids, cand_sc, cand_n, pointers[1], row_nf, pointers[14], pointers[15], pointers[16] });
                        ints(&a, &.{ z.score_stride, idw, g.top, g.ratio, r0 });
                        try cuda.launch.launch(qi.finalize, .{ .grid = .{ .x = sm }, .block = .{ .x = 256 }, .shared = 0 }, s, &a);
                    }
                }
            } else {
                a = .{};
                ptrs(&a, &.{ pointers[11], pointers[12], pointers[1], pointers[5], pointers[6] });
                a.add(p.eps);
                ints(&a, &.{ p.rows, g.index_dim, g.rotary / 2, g.ratio });
                try k.go(s, 1, .{ p.rows / g.ratio + 2, 1, 1 }, 128, &a);
                if (p.cache_only) return;
                if (z.sparse) {
                    a = .{};
                    ptrs(&a, &.{ pointers[10], pointers[12], pointers[1], pointers[13] });
                    ints(&a, &.{ z.score_stride, g.index_heads, g.ratio, g.top });
                    try k.go(s, 2, .{ p.rows, (z.score_stride + 63) / 64, 1 }, 256, &a);
                    a = .{};
                    ptrs(&a, &.{ pointers[13], pointers[1], pointers[14], pointers[15], pointers[16] });
                    ints(&a, &.{ z.score_stride, try g.ids(), g.top, g.ratio });
                    try k.go(s, 3, .{ p.rows, 1, 1 }, 1024, &a);
                }
            }
            a = .{};
            ptrs(&a, &.{ pointers[7], pointers[8], pointers[9], pointers[1], pointers[17], pointers[18], pointers[19], pointers[14], pointers[15], pointers[16] });
            ints(&a, &.{ g.heads, g.kv, g.heads / g.kv, 512, z.chunks });
            a.add(@as(f32, 0.0625));
            ints(&a, &.{ try g.ids(), @intFromBool(z.sparse) });
            try k.go(s, 4, .{ p.rows, g.kv, z.chunks }, 128, &a);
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
    try g.note(layer, "self_attn", "query", views[7], rows, g.c.heads * 256, .bf16, 0);
    var key = views[8];
    key.offset += base_pos * g.c.kv_heads * 256 * 2;
    try g.note(layer, "self_attn", "key", key, rows, g.c.kv_heads * 256, .bf16, 0);
    var value = views[9];
    value.offset += base_pos * g.c.kv_heads * 256 * 2;
    try g.note(layer, "self_attn", "value", value, rows, g.c.kv_heads * 256, .bf16, 0);
    try g.note(layer, "self_attn", "index_query", views[10], rows, g.c.index_heads * g.c.index_dim, .bf16, 0);
    const plan = try @import("attention_plan.zig").Plan.init(geometry, p);
    for (0..plan.pool_count) |i| {
        var pooled = views[12];
        pooled.offset += (plan.first_pool + i) * g.c.index_dim * 2;
        try g.note(layer, "self_attn", "pooled", pooled, 1, g.c.index_dim, .bf16, (plan.first_pool + i + 1) * g.c.index_ratio - 1);
    }
    for (0..rows) |r| if (plan.needs_scores and plan.sparse[r] != 0) {
        var scores = views[13];
        scores.offset += r * z.score_stride * 4;
        try g.note(layer, "self_attn", "scores", scores, 1, @intCast(plan.complete[r]), .f32, r);
    };
    try g.note(layer, "self_attn", "parts_output", views[17], rows, g.c.heads * z.chunks * 256, .f32, 0);
    try g.note(layer, "self_attn", "parts_max", views[18], rows, g.c.heads * z.chunks, .f32, 0);
    try g.note(layer, "self_attn", "parts_denominator", views[19], rows, g.c.heads * z.chunks, .f32, 0);
    try g.note(layer, "self_attn", "attention", views[20], rows, out_width, .bf16, 0);
}
