//! Mini's CUDA forward scratch: buffers no step of a forward holds together share the bytes of one arena.
const std = @import("std");
const config = @import("config.zig");
const attention = @import("kernels.zig");
const modelopt = @import("modelopt.zig");
const loop_math = @import("loop_math_cuda.zig");

/// The forward's transient buffers, each named as its Model.s field; ids, rows and blocks stay apart.
pub const Buf = enum { t, normalized, attn_heads, k_conv, v_conv, q_prepared, rel_prepared, attn_out, messages, raw, zeta, q_raw, rel_raw, gate, sink, k_raw, v_raw, k_dynamic, v_dynamic, rel_table, part_o, part_ml, route_pick, route_weights, route_scores, moe_out, moe_scratch, logits, hidden };
pub const Sizes = std.EnumArray(Buf, usize);

/// The buffers each step of a visit (loop_round.zig) and the draw after the head (loop_draw.zig) hold at once.
pub const phases = [_][]const Buf{
    &.{ .messages, .raw, .zeta, .normalized }, // attention gates and mixes
    &.{ .messages, .normalized, .q_raw, .k_raw, .v_raw, .rel_raw, .gate, .sink, .k_dynamic, .v_dynamic }, // projections
    &.{ .messages, .q_raw, .rel_raw, .gate, .sink, .k_raw, .v_raw, .k_dynamic, .v_dynamic, .k_conv, .v_conv }, // K/V convs
    &.{ .messages, .q_raw, .k_conv, .v_conv, .rel_raw, .sink, .gate, .q_prepared, .rel_prepared, .rel_table, .part_o, .part_ml, .attn_heads },
    &.{ .messages, .attn_heads, .attn_out }, // wo
    &.{ .messages, .attn_out, .t }, // the attention conv
    &.{ .messages, .t, .raw, .zeta, .normalized }, // the MLP gate and mix
    &.{ .t, .normalized, .route_scores, .route_pick, .route_weights }, // the router
    &.{ .t, .normalized, .route_pick, .route_weights, .moe_scratch, .moe_out }, // the experts
    &.{ .t, .moe_out }, // the MLP conv
    &.{ .hidden, .logits }, // the final mix and the head
    &.{ .t, .logits }, // greedy draws: top1 keeps its values in t
};

/// Each buffer's offset and 256-byte rounded length in an arena of `bytes`.
pub const Arena = struct {
    bytes: usize = 0,
    off: Sizes = .initFill(0),
    len: Sizes = .initFill(0),

    pub fn ptr(a: *const Arena, base: u64, b: Buf) u64 {
        return base + a.off.get(b);
    }

    /// Every buffer's [start, end) in an arena at `base`.
    pub fn ranges(a: *const Arena, base: u64) std.EnumArray(Buf, [2]u64) {
        var r: std.EnumArray(Buf, [2]u64) = .initUndefined();
        for (std.enums.values(Buf)) |b| r.set(b, .{ a.ptr(base, b), a.ptr(base, b) + a.len.get(b) });
        return r;
    }

    /// Two [start, end) ranges share no byte.
    pub fn disjoint(x: [2]u64, y: [2]u64) bool {
        return x[1] <= y[0] or y[1] <= x[0];
    }

    /// Places `bufs` one after another from `start`; returns their end.
    fn pack(a: *Arena, start: usize, bufs: []const Buf) error{ScratchOverflow}!usize {
        var at = start;
        for (bufs) |b| {
            a.off.set(b, at);
            at = std.math.add(usize, at, a.len.get(b)) catch return error.ScratchOverflow;
        }
        return at;
    }
};

/// The first two buffers a phase holds at once whose ranges overlap; null when every phase is disjoint.
pub fn overlapping(r: std.EnumArray(Buf, [2]u64)) ?[2]Buf {
    for (phases) |live| for (live, 0..) |x, i| for (live[i + 1 ..]) |y| {
        if (!Arena.disjoint(r.get(x), r.get(y))) return .{ x, y };
    };
    return null;
}

pub fn align256(n: usize) error{ScratchOverflow}!usize {
    const up = std.math.add(usize, n, 255) catch return error.ScratchOverflow;
    return up & ~@as(usize, 255);
}

fn mul(xs: []const usize) error{ScratchOverflow}!usize {
    var p: usize = 1;
    for (xs) |x| p = std.math.mul(usize, p, x) catch return error.ScratchOverflow;
    return p;
}

/// A ring of `raw` keys rounded up to a tile; refused past the kernels' signed int arguments (kernels.zig `int`).
fn checkedRing(raw: usize) error{BadScratchShape}!u32 {
    const up = std.math.add(usize, raw, attention.tile_keys - 1) catch return error.BadScratchShape;
    const aligned = up & ~@as(usize, attention.tile_keys - 1);
    if (aligned > std.math.maxInt(i32)) return error.BadScratchShape;
    return @intCast(aligned);
}

/// Each buffer's bytes for passes of `rows`, attention calls of `prompt_rows` and heads of `round_rows` rows.
pub fn sizesFor(c: *const config.Text, rows: usize, prompt_rows: usize, round_rows: usize, context: usize) !Sizes {
    if (rows == 0 or prompt_rows == 0 or round_rows == 0 or context == 0) return error.BadScratchShape;
    for ([_]u32{ c.hidden, c.window, c.d_rel, c.unpadded_vocab, c.experts, c.global.q, c.global.kv, c.global.dim, c.local.q, c.local.kv, c.local.dim }) |x|
        if (x == 0) return error.BadScratchShape;
    if (c.local.kv != c.global.kv or c.local.dim != c.global.dim) return error.BadScratchShape; // one K/V width a visit
    _ = try checkedRing(context);
    const slide_rows = @min(prompt_rows, context);
    _ = try checkedRing(std.math.add(usize, c.window, slide_rows - 1) catch return error.BadScratchShape);
    const h: usize = c.hidden;
    const gq: usize = c.global.q;
    const qh: usize = @max(c.local.q, c.global.q); // query rows are sized for the wider of the two layer kinds
    const q = try mul(&.{ qh, c.global.dim });
    const kv = try mul(&.{ c.local.kv, c.local.dim });
    const local = attention.Layer.sliding(c.window, @intCast(slide_rows));
    const global = attention.Layer.global(@intCast(context));
    const heads_slots = @max(try mul(&.{ c.local.q, attention.slotsFor(local, context) }), try mul(&.{ gq, attention.slotsFor(global, context) }));
    const part_slots = try mul(&.{ prompt_rows, heads_slots });
    var s: Sizes = .initUndefined();
    s.set(.t, try mul(&.{ rows, h, 4 }));
    s.set(.normalized, try mul(&.{ 3, rows, h, 2 }));
    s.set(.attn_heads, try mul(&.{ rows, q, 2 }));
    s.set(.k_conv, try mul(&.{ rows, kv, 2 }));
    s.set(.v_conv, try mul(&.{ rows, kv, 2 }));
    s.set(.q_prepared, try mul(&.{ rows, q, 2 }));
    s.set(.rel_prepared, try mul(&.{ rows, qh, c.d_rel, 2 }));
    s.set(.attn_out, try mul(&.{ rows, h, 2 }));
    s.set(.messages, try mul(&.{ 4, rows, h, 4 }));
    s.set(.raw, try mul(&.{ 3, rows, h, 4 }));
    s.set(.zeta, try mul(&.{ 3, rows, loop_math.rank, 2 }));
    s.set(.q_raw, try mul(&.{ rows, q, 2 }));
    s.set(.rel_raw, try mul(&.{ rows, qh, c.d_rel, 2 }));
    s.set(.gate, try mul(&.{ rows, q, 2 }));
    s.set(.sink, try mul(&.{ rows, qh, 2 }));
    s.set(.k_raw, try mul(&.{ rows, kv, 2 }));
    s.set(.v_raw, try mul(&.{ rows, kv, 2 }));
    s.set(.k_dynamic, try mul(&.{ rows, c.global.kv, config.conv_taps, 4 }));
    s.set(.v_dynamic, try mul(&.{ rows, c.global.kv, config.conv_taps, 4 }));
    s.set(.rel_table, try mul(&.{ prompt_rows, qh, attention.extent, 2 }));
    s.set(.part_o, try mul(&.{ part_slots, attention.head_dim, 4 }));
    s.set(.part_ml, try mul(&.{ part_slots, 8 }));
    s.set(.route_pick, try mul(&.{ rows, c.experts, 4 }));
    s.set(.route_weights, try mul(&.{ rows, c.experts, 4 }));
    s.set(.route_scores, try mul(&.{ rows, c.experts, 4 }));
    s.set(.moe_out, try mul(&.{ rows, h, 2 }));
    s.set(.moe_scratch, try modelopt.scratchBytes(rows, c.topk, h, c.expert_inter));
    s.set(.logits, try mul(&.{ round_rows, c.unpadded_vocab, 4 }));
    s.set(.hidden, try mul(&.{ rows, h, 2 }));
    return s;
}

/// One arena for `sizes`: each group starts past every group a phase holds with it, whatever the sizes.
pub fn planArena(sizes: Sizes) error{ScratchOverflow}!Arena {
    var a: Arena = .{};
    for (std.enums.values(Buf)) |b| a.len.set(b, try align256(@max(sizes.get(b), 1)));
    const t_end = try a.pack(0, &.{.t});
    const norm_end = try a.pack(t_end, &.{.normalized});
    const heads_end = try a.pack(0, &.{.attn_heads});
    const prep_end = try a.pack(heads_end, &.{ .k_conv, .v_conv, .q_prepared, .rel_prepared });
    const out_end = try a.pack(@max(t_end, heads_end), &.{.attn_out});
    const msg_end = try a.pack(@max(norm_end, prep_end, out_end), &.{.messages});
    const gate_end = try a.pack(msg_end, &.{ .raw, .zeta });
    const keep_end = try a.pack(msg_end, &.{ .q_raw, .rel_raw, .gate, .sink });
    const proj_end = try a.pack(keep_end, &.{ .k_raw, .v_raw, .k_dynamic, .v_dynamic });
    const attend_end = try a.pack(keep_end, &.{ .rel_table, .part_o, .part_ml });
    const route_end = try a.pack(norm_end, &.{ .route_pick, .route_weights });
    const score_end = try a.pack(route_end, &.{.route_scores});
    const moe_end = try a.pack(route_end, &.{ .moe_out, .moe_scratch });
    const head_end = try a.pack(t_end, &.{ .logits, .hidden });
    a.bytes = @max(gate_end, proj_end, attend_end, score_end, moe_end, head_end);
    return a;
}

pub fn plan(c: *const config.Text, rows: usize, prompt_rows: usize, round_rows: usize, context: usize) !Arena {
    return planArena(try sizesFor(c, rows, prompt_rows, round_rows, context));
}

/// Bytes the buffers take side by side, each rounded as in an arena.
pub fn unaliasedBytes(sizes: Sizes) error{ScratchOverflow}!usize {
    var total: usize = 0;
    for (std.enums.values(Buf)) |b| total = std.math.add(usize, total, try align256(@max(sizes.get(b), 1))) catch return error.ScratchOverflow;
    return total;
}

const t = std.testing;
const mib = 1 << 20;

fn parse(a: std.mem.Allocator, json: []const u8) !config.Text {
    var why: config.Why = .{};
    return (try config.parse(a, json, &why)).text;
}

/// The largest bytes any phase holds at once: no layout of these buffers is smaller.
fn clique(a: *const Arena) usize {
    var most: usize = 0;
    for (phases) |live| {
        var sum: usize = 0;
        for (live) |b| sum += a.len.get(b);
        most = @max(most, sum);
    }
    return most;
}

fn expectSound(sizes: Sizes) !Arena {
    const a = try planArena(sizes);
    for (std.enums.values(Buf)) |b| {
        try t.expectEqual(@as(usize, 0), a.off.get(b) % 256);
        try t.expectEqual(@as(usize, 0), a.len.get(b) % 256);
        try t.expect(a.len.get(b) >= sizes.get(b) and a.off.get(b) + a.len.get(b) <= a.bytes);
        var held = false;
        for (phases) |live| held = held or std.mem.indexOfScalar(Buf, live, b) != null;
        try t.expect(held);
    }
    try t.expectEqual(@as(?[2]Buf, null), overlapping(a.ranges(0)));
    try t.expect(a.bytes >= clique(&a) and a.bytes < try unaliasedBytes(sizes));
    return a;
}

test "loop_scratch: every buffer is 256-byte aligned inside the arena and no phase's buffers overlap" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mini = try parse(arena.allocator(), @import("config_test.zig").mini);
    const tiny = try parse(arena.allocator(), @import("config_test.zig").tiny_mini);
    var wide = mini;
    wide.global.q = 64; // queries wider than two hidden rows: attn_heads past t, attn_out past attn_heads
    try t.expect(@as(usize, wide.global.q) * wide.global.dim > 2 * @as(usize, wide.hidden));
    _ = try expectSound(.initFill(257)); // odd sizes: every length rounds, so a short alignment shows at once
    for ([_]usize{ 2048, 4096, 8192 }) |rows| for ([_]usize{ 4096, 65536, 262144, 1048576 }) |context| {
        for ([_]*const config.Text{ &mini, &tiny, &wide }) |c| _ = try expectSound(try sizesFor(c, rows, 2048, 128, context));
    };
}

test "loop_scratch: Mini's arena saves what each served shape held apart" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mini = try parse(arena.allocator(), @import("config_test.zig").mini);
    const tiny = try parse(arena.allocator(), @import("config_test.zig").tiny_mini);
    const cases = [_]struct { c: *const config.Text, rows: usize, context: usize, saved: usize }{
        .{ .c = &mini, .rows = 8192, .context = 65536, .saved = 1168 },
        .{ .c = &mini, .rows = 8192, .context = 262144, .saved = 1324 },
        .{ .c = &mini, .rows = 8192, .context = 1048576, .saved = 1324 },
        .{ .c = &mini, .rows = 4096, .context = 65536, .saved = 711 },
        .{ .c = &mini, .rows = 2048, .context = 65536, .saved = 404 },
        .{ .c = &tiny, .rows = 8192, .context = 65536, .saved = 85 },
    };
    for (cases) |x| {
        const sizes = try sizesFor(x.c, x.rows, 2048, 128, x.context);
        const a = try expectSound(sizes);
        const apart = try unaliasedBytes(sizes);
        std.debug.print("loop_scratch: hidden={d} rows={d} context={d} apart={d} arena={d} clique={d} saved={d} bytes\n", .{ x.c.hidden, x.rows, x.context, apart, a.bytes, clique(&a), apart - a.bytes });
        try t.expect(apart - a.bytes >= x.saved * mib);
    }
}

test "loop_scratch: disjoint refuses ranges sharing a byte and accepts adjacent ones" {
    try t.expect(!Arena.disjoint(.{ 0, 512 }, .{ 256, 512 }));
    try t.expect(!Arena.disjoint(.{ 256, 512 }, .{ 0, 512 }));
    try t.expect(!Arena.disjoint(.{ 0, 512 }, .{ 0, 512 }));
    try t.expect(Arena.disjoint(.{ 0, 512 }, .{ 512, 768 }));
    try t.expect(Arena.disjoint(.{ 512, 768 }, .{ 0, 512 }));
    var a = try planArena(.initFill(256));
    a.off.set(.logits, a.off.get(.t));
    try t.expectEqual(@as(?[2]Buf, .{ .t, .logits }), overlapping(a.ranges(0)));
}

test "loop_scratch: overflowing sizes and impossible shapes are refused by name" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mini = try parse(arena.allocator(), @import("config_test.zig").mini);
    try t.expectError(error.ScratchOverflow, align256(std.math.maxInt(usize) - 3));
    try t.expectEqual(@as(usize, 512), try align256(257));
    var huge: Sizes = .initFill(256);
    huge.set(.moe_scratch, std.math.maxInt(usize) - 3);
    try t.expectError(error.ScratchOverflow, planArena(huge));
    try t.expectError(error.ScratchOverflow, unaliasedBytes(huge));
    huge.set(.moe_scratch, std.math.maxInt(usize) / 2);
    huge.set(.moe_out, std.math.maxInt(usize) / 2);
    try t.expectError(error.ScratchOverflow, planArena(huge));
    try t.expectError(error.ScratchOverflow, sizesFor(&mini, 8192, std.math.maxInt(usize) / 4, 128, 65536));
    for ([_][4]usize{ .{ 0, 2048, 128, 65536 }, .{ 8192, 0, 128, 65536 }, .{ 8192, 2048, 0, 65536 }, .{ 8192, 2048, 128, 0 }, .{ 8192, 2048, 128, 1 << 32 } }) |x|
        try t.expectError(error.BadScratchShape, sizesFor(&mini, x[0], x[1], x[2], x[3]));
    var narrow = mini;
    narrow.window = 0;
    try t.expectError(error.BadScratchShape, sizesFor(&narrow, 8192, 2048, 128, 65536));
    try t.expectError(error.BadExperts, sizesFor(&mini, 8193, 2048, 128, 65536));
    var none = mini;
    none.topk = 0;
    try t.expectError(error.BadExperts, sizesFor(&none, 8192, 2048, 128, 65536));
}

test "loop_scratch: query rows take the wider layer kind's heads; unequal K/V widths are refused" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mini = try parse(arena.allocator(), @import("config_test.zig").mini);
    var wide = mini;
    wide.local = .{ .q = 32, .kv = 8, .dim = 128 };
    wide.global = .{ .q = 24, .kv = 8, .dim = 128 };
    wide.d_rel = 16;
    const s = try sizesFor(&wide, 8192, 2048, 128, 65536);
    for ([_]Buf{ .q_raw, .q_prepared, .attn_heads, .gate }) |b| try t.expect(s.get(b) >= 64 * mib);
    for ([_]Buf{ .rel_raw, .rel_prepared }) |b| try t.expect(s.get(b) >= 8 * mib);
    try t.expect(s.get(.sink) >= 512 << 10 and s.get(.rel_table) >= 128 * mib);
    _ = try expectSound(s);
    const same = try sizesFor(&mini, 8192, 2048, 128, 65536);
    try t.expectEqual(@as(usize, 8192 * 24 * 128 * 2), same.get(.q_raw));
    var kv = mini;
    kv.global.kv = 12;
    try t.expectError(error.BadScratchShape, sizesFor(&kv, 8192, 2048, 128, 65536));
    var dim = mini;
    dim.local.dim = 64;
    try t.expectError(error.BadScratchShape, sizesFor(&dim, 8192, 2048, 128, 65536));
}

test "loop_scratch: rings past the kernels' signed int arguments are refused before any narrowing" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mini = try parse(arena.allocator(), @import("config_test.zig").mini);
    const top: usize = std.math.maxInt(i32);
    try t.expectError(error.BadScratchShape, sizesFor(&mini, 8192, 2048, 128, top - 62)); // aligns to maxInt(i32) + 1
    _ = try sizesFor(&mini, 8192, 2048, 128, top - 63);
    var far = mini;
    far.window = std.math.maxInt(u32);
    try t.expectError(error.BadScratchShape, sizesFor(&far, 8192, 2048, 128, 65536));
    far.window = @intCast(top - 2047); // plus 2047 prompt rows: maxInt(i32), which rounds past it
    try t.expectError(error.BadScratchShape, sizesFor(&far, 8192, 2048, 128, 65536));
    far.window = @intCast(top - 2047 - 63);
    _ = try sizesFor(&far, 8192, 2048, 128, 65536);
}
