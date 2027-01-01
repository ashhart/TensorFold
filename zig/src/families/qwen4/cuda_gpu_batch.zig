//! One grid per operation over independent stream states. The inference stream orders table reuse.
const std = @import("std");
const plan = @import("cuda_batch_plan.zig");
const qsa = @import("cuda_attention.zig");
const gdn = @import("cuda_gdn.zig");
const work = @import("cuda_scratch.zig");
const GdnLane = extern struct { conv: u64, state: u64, conv_out: u64, state_out: u64, row0: i32, rows: i32 };
const PleLane = plan.PleLane;
const shared = (16 + 4 * 32) * (256 + 8) * 2 + 16 * (32 + 8) * 2;
const sums_offset = plan.sums_offset;

pub fn Kernels(comptime C: type) type {
    return struct {
        stage: ?C.DeviceBuffer = null,
        chain: ?C.Function = null,
        conv: ?C.Function = null,
        tails: ?C.Function = null,
        attn: ?[6]C.Function = null,

        fn attention(k: anytype) ![6]C.Function {
            var f: [6]C.Function = undefined;
            const names = [_][:0]const u8{ "fn_attn_prep_lanes", "fn_qsa_pool_lanes", "fn_qsa_scores_lanes", "fn_qsa_select_lanes", "fn_attn_chunks_lanes", "fn_attn_merge_lanes" };
            for (names, [_]usize{ 256, 128, 256, 1024, 128, 256 }, 0..) |name, n, i| {
                f[i] = try (if (i == 3) k.batch else k.attention).function(name);
                if (try f[i].attribute(.max_threads_per_block) < n) return error.Qwen4AttentionThreads;
            }
            try f[4].allowDynamicShared(shared);
            return f;
        }

        pub fn load(self: *@This(), g: anytype) !void {
            if (comptime !@hasDecl(C.Module, "optionalFunction")) return;
            if (g.gdn) |k| self.chain = try k.module.optionalFunction("qwen4_gdn_lanes");
            if (g.lexical) |k| {
                self.conv = try k.module.optionalFunction("qwen4_ple_lanes");
                self.tails = try k.module.optionalFunction("qwen4_ple_tails");
            }
            if (g.attention) |k| self.attn = try attention(k);
            if (self.chain == null and self.conv == null and self.attn == null) return;
            const bytes = try plan.stageBytes(g.c.streams);
            self.stage = try g.backend.allocate(bytes);
        }
    };
}

fn valid(g: anytype, b: anytype, offset: usize, bytes: usize, alignment: usize) bool {
    return b.d == g.backend.driver and b.ptr != 0 and offset <= b.len and bytes <= b.len - offset and
        b.ptr <= std.math.maxInt(u64) - b.len and (b.ptr + offset) % alignment == 0;
}

fn tensor(g: anytype, t: anytype, rows: usize, width: usize) bool {
    if (t.kind != .bf16 or t.rows != rows or t.width != width) return false;
    const bytes = t.bytes() catch return false;
    return (t.allocation_bytes == 0 or bytes <= t.allocation_bytes) and valid(g, t.buffer, t.offset, bytes, 2);
}

fn ptr(v: anytype) u64 {
    return v.buffer.ptr + v.offset;
}

fn span(g: anytype, v: anytype, need: usize) bool {
    return v.len >= need and valid(g, v.buffer, v.offset, v.len, 16);
}

fn ints(a: anytype, values: []const usize) void {
    for (values) |v| a.add(@as(c_int, @intCast(v)));
}

fn ptrs(a: anytype, values: []const u64) void {
    for (values) |v| a.add(v);
}

fn launch(g: anytype, f: anytype, grid: [3]usize, threads: u32, smem: u32, a: anytype) !void {
    const C = @TypeOf(g.*).Cuda;
    try C.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = smem }, g.backend.stream, a);
}

pub fn deltaBatch(g: anytype, w: anytype, segments: anytype, layer: usize, x: anytype, y: anytype) !bool {
    const C = @TypeOf(g.*).Cuda;
    const f = g.batch.chain orelse return false;
    const stage = g.batch.stage orelse return false;
    const p = plan.Plan.init(g, segments, layer, x.rows, null) orelse return false;
    const c = g.c;
    if (c.key_dim != 128 or c.value_dim != 128 or c.conv != 4 or p.stride == 0) return false;
    const flags = gdn.weightFlags(w.conv_bf16, w.norm.mid_bf16);
    const z = gdn.sizes(.{ .keys = c.key_heads, .values = c.value_heads, .eps = c.eps, .rows = 1, .weight_flags = flags, .row_stride = p.stride }) catch return false;
    if (z.projection % 16 != 0 or !tensor(g, x, x.rows, z.projection / 2) or ptr(x) % 16 != 0 or !tensor(g, y, x.rows, z.output / 2) or
        !valid(g, w.conv, 0, z.conv_weight, 4) or !valid(g, w.norm.buffer, 0, z.norm, 4) or
        !valid(g, w.alog, 0, z.scalar, 4) or !valid(g, w.dt, 0, z.scalar, 4)) return false;
    var lanes: [plan.lanes]GdnLane = undefined;
    var off: usize = 0;
    for (segments, 0..) |seg, i| {
        const s = seg.state;
        const l = s.layout.layers[layer];
        const cs = s.current(l.conv) catch return false;
        const st = s.current(l.recurrent) catch return false;
        const co = s.rowSpan(l.conv) catch return false;
        const so = s.rowSpan(l.recurrent) catch return false;
        if (!span(g, cs, z.conv_state) or !span(g, st, z.state) or !span(g, co, z.conv_state) or
            !span(g, so, z.state) or ptr(cs) == ptr(co) or ptr(st) == ptr(so)) return false;
        lanes[i] = .{ .conv = ptr(cs), .state = ptr(st), .conv_out = ptr(co), .state_out = ptr(so), .row0 = @intCast(off), .rows = @intCast(s.rows) };
        off += s.rows;
    }
    const bytes = std.mem.sliceAsBytes(lanes[0..segments.len]);
    if (!valid(g, stage, 0, bytes.len, 8)) return false;
    var a: C.Args = .{};
    ptrs(&a, &.{ stage.ptr, ptr(x), w.conv.ptr, w.alog.ptr, w.dt.ptr, w.norm.buffer.ptr, ptr(y) });
    a.add(c.eps);
    ints(&a, &.{ c.key_heads, c.value_heads, @intFromBool(c.gate == .sigmoid), flags });
    a.add(@as(u64, p.stride));
    try g.backend.write(stage, 0, bytes);
    try launch(g, f, .{ c.value_heads, segments.len, 1 }, 1024, 0, &a);
    return true;
}

pub fn pleBatch(g: anytype, w: anytype, segments: anytype, layer: usize, x: anytype, h: anytype, gated: anytype, normed: anytype) !bool {
    const C = @TypeOf(g.*).Cuda;
    const conv = g.batch.conv orelse return false;
    const tails = g.batch.tails orelse return false;
    const k = g.lexical orelse return false;
    const stage = g.batch.stage orelse return false;
    const p = plan.Plan.init(g, segments, layer, x.rows, null) orelse return false;
    const c = g.c;
    const z = @import("cuda_ple.zig").sizes(c, p.widest, p.stride, false) catch return false;
    const wide = c.wide();
    const taps = (c.ple_conv - 1) * c.ngram;
    if (wide % 8 != 0 or z[9] / 16 > std.math.maxInt(i32) or
        !tensor(g, x, x.rows, wide + c.hidden) or !tensor(g, h, x.rows, wide) or
        !tensor(g, gated, x.rows, wide) or !tensor(g, normed, x.rows, wide) or ptr(normed) % 16 != 0 or
        !valid(g, stage, 0, sums_offset + x.rows * c.streams * 4, 8) or !valid(g, w.conv, 0, z[8], 4)) return false;
    for ([_]C.DeviceBuffer{ w.key_norm.buffer, w.query_norm.buffer, w.conv_norm.buffer }) |b|
        if (!valid(g, b, 0, wide * 4, 4)) return false;
    var lanes: [plan.lanes]PleLane = undefined;
    var off: usize = 0;
    for (segments, 0..) |seg, i| {
        const s = seg.state;
        const l = s.layout.layers[layer];
        const tail = s.current(l.ple) catch return false;
        const kept = s.rowSpan(l.ple) catch return false;
        if (!span(g, tail, z[9]) or !span(g, kept, z[9]) or ptr(tail) == ptr(kept)) return false;
        lanes[i] = .{ .tail = ptr(tail), .kept = ptr(kept), .row0 = @intCast(off), .rows = @intCast(s.rows) };
        off += s.rows;
    }
    const sums = stage.ptr + sums_offset;
    try g.backend.write(stage, 0, std.mem.sliceAsBytes(lanes[0..segments.len]));
    var a: C.Args = .{};
    ptrs(&a, &.{ ptr(x), ptr(x) + wide * 2, ptr(h), w.key_norm.buffer.ptr, w.query_norm.buffer.ptr, ptr(gated), sums });
    a.add(c.eps);
    ints(&a, &.{ c.hidden, c.streams });
    try launch(g, k.f[0], .{ x.rows, 1, 1 }, 512, 0, &a);
    a = .{};
    ptrs(&a, &.{ stage.ptr, ptr(gated), sums, w.conv_norm.buffer.ptr, w.conv.ptr, ptr(h), ptr(normed) });
    a.add(c.eps);
    ints(&a, &.{ c.hidden, c.streams, c.ple_conv, c.ngram });
    try launch(g, conv, .{ p.widest, (wide + 511) / 512, segments.len }, 512, 0, &a);
    a = .{};
    ptrs(&a, &.{ stage.ptr, ptr(normed), p.stride / 16 });
    ints(&a, &.{ wide / 8, taps });
    try launch(g, tails, .{ (z[9] / 16 + 255) / 256, p.widest, segments.len }, 256, 0, &a);
    return true;
}

pub fn indexedBatch(g: anytype, scratch: anytype, w: anytype, segments: anytype, layer: usize, x: anytype, y: anytype) !bool {
    const G = @TypeOf(g.*);
    const C = G.Cuda;
    const f = g.batch.attn orelse return false;
    const stage = g.batch.stage orelse return false;
    const rope = g.rope orelse return false;
    if (g.pointwise == null or g.c.kv_heads == 0 or g.c.index_ratio == 0 or scratch.backend != g.backend) return false;
    var table: plan.Table = .{};
    const p = plan.Plan.init(g, segments, layer, x.rows, &table) orelse return false;
    var problem: @import("config.zig").Problem = .{};
    const geom = qsa.Geometry.of(g.c, &problem) catch return false;
    // Size the transient arrays for all rows and the longest live prefix. Each cache uses its own capacity.
    const call: qsa.Call = .{ .rows = x.rows, .start = p.live -| x.rows, .capacity = @max(p.live, x.rows), .eps = g.c.eps, .gate = false, .phase_scratch = true };
    const z = qsa.sizes(geom, call) catch return false;
    if ((z.sparse and geom.index_heads != 4) or z.chunks > 65535 or z.score_stride > 65535 * 256 or
        !tensor(g, x, x.rows, geom.projectionWidth()) or !tensor(g, y, x.rows, geom.heads * 256) or
        !valid(g, stage, 0, table.bytes(x.rows).len, 8)) return false;
    const weights = [_]C.DeviceBuffer{ w.qn.buffer, w.kn.buffer, w.iqn.buffer, w.ikn.buffer, rope };
    for (weights, 2..) |b, i| if (!valid(g, b, 0, z.bytes[i], 4)) return false;
    for (segments, 0..) |seg, i| {
        const s = seg.state;
        const l = s.layout.layers[layer];
        const cap = s.layout.capacity;
        const kv = cap * geom.kv * 512;
        for ([_]@import("state_layout.zig").Range{ l.key, l.value, l.index, l.pooled }, [_]usize{ kv, kv, cap * 256, @max(1, cap / geom.ratio) * 256 }, 0..) |range, need, j| {
            const v = s.kv(range) catch return false;
            if (!span(g, v, need)) return false;
            table.ptrs[i][j] = ptr(v);
        }
    }
    const layout = work.layout(z, call) catch return false;
    const mark = scratch.used;
    defer scratch.rewind(mark) catch unreachable;
    const tmp = try scratch.take(1, (try std.math.add(usize, layout.stats.peak, 3)) / 4, .f32);
    if (!valid(g, tmp.buffer, tmp.offset, layout.stats.peak, 16)) return false;
    var b: [23]u64 = @splat(0);
    for (work.transient, layout.offsets) |i, offset| b[i] = ptr(tmp) + offset;
    const lp = stage.ptr;
    const li = lp + @offsetOf(plan.Table, "shift");
    const idw = try geom.ids();
    const groups = geom.heads / geom.kv;
    const sparse = @intFromBool(z.sparse);
    try g.backend.write(stage, 0, table.bytes(x.rows));
    var a: C.Args = .{};
    ptrs(&a, &.{ ptr(x), lp, li, weights[0].ptr, weights[1].ptr, weights[2].ptr, rope.ptr, b[7], b[10] });
    a.add(call.eps);
    ints(&a, &.{ x.width, geom.heads, geom.kv, geom.index_heads, geom.index_dim, geom.rotary / 2 });
    try launch(g, f[0], .{ x.rows, geom.heads + geom.kv + geom.index_heads + 1, 1 }, 256, 0, &a);
    a = .{};
    ptrs(&a, &.{ lp, li, weights[3].ptr, rope.ptr });
    a.add(call.eps);
    ints(&a, &.{ geom.index_dim, geom.rotary / 2, geom.ratio });
    try launch(g, f[1], .{ p.widest / geom.ratio + 2, segments.len, 1 }, 128, 0, &a);
    if (z.sparse) {
        a = .{};
        ptrs(&a, &.{ b[10], lp, li, b[13] });
        ints(&a, &.{ z.score_stride, geom.ratio, geom.top });
        try launch(g, f[2], .{ (p.widest + 7) / 8, (z.score_stride + 255) / 256, segments.len }, 256, 0, &a);
        a = .{};
        ptrs(&a, &.{ b[13], li, b[14], b[15], b[16] });
        ints(&a, &.{ z.score_stride, idw, geom.top, geom.ratio });
        try launch(g, f[3], .{ x.rows, 1, 1 }, 1024, 0, &a);
    }
    a = .{};
    ptrs(&a, &.{ b[7], lp, li, b[17], b[18], b[19], b[14], b[15], b[16] });
    ints(&a, &.{ geom.heads, geom.kv, groups, 512, z.chunks });
    a.add(@as(f32, 0.0625));
    ints(&a, &.{ idw, sparse });
    try launch(g, f[4], .{ x.rows, geom.kv, z.chunks }, 128, shared, &a);
    a = .{};
    ptrs(&a, &.{ b[17], b[18], b[19], li, b[20], b[15], b[16] });
    ints(&a, &.{ geom.heads, geom.kv, groups, 512, z.chunks, sparse });
    try launch(g, f[5], .{ x.rows, geom.heads, 1 }, 256, 0, &a);
    const out: @TypeOf(y) = .{ .buffer = tmp.buffer, .offset = @intCast(b[20] - tmp.buffer.ptr), .rows = y.rows, .width = y.width, .kind = .bf16 };
    try @import("cuda_state_ops.zig").Operations(C, G).gate(g, out, x, w.qn.buffer, y);
    return true;
}
