//! Host proofs that a 1024-row Inkling 2 Metal prompt chunk fits main's buffers and nests main's 256-row cuts.
const std = @import("std");
const st = @import("state.zig");
const ap = @import("attention_plan.zig");
const depth = @import("decode_depth.zig");
const dense_plan = @import("dense_plan.zig");
const experts = @import("experts.zig");
const loop = @import("loop.zig");
const rows_ = @import("prefill_rows.zig");
const ready = @import("prefill_ready.zig");

const t = std.testing;
const none = [_][]const u32{};

fn plans(len: usize, max_rows: u32, streams: usize, stops: []const []const u32) ![2][]usize {
    const wide = try ready.ends(t.allocator, len, rows_.wide_rows, max_rows, streams, stops);
    errdefer t.allocator.free(wide);
    return .{ wide, try ready.ends(t.allocator, len, rows_.default_rows, max_rows, streams, stops) };
}

fn free(p: [2][]usize) void {
    for (p) |x| t.allocator.free(x);
}

/// main's feedChunk cut and step cap as they stood inline before prefill_rows took them, restated with renamed inputs.
fn mainCut(base: usize, ids_len: usize, prefill_rows: u32, cap: u32, chunks: []const u32, marks: []const u32) usize {
    var end: usize = @min(ids_len, if (cap > 0) @min(prefill_rows, cap) else prefill_rows);
    for (chunks) |x| if (x > base and x < base + end) {
        end = x - base;
    };
    for (marks) |x| if (x > base and x < base + end) {
        end = x - base;
    };
    return end;
}

fn mainCap(max_rows: u32, count: usize) u32 {
    const busy: u32 = if (count > 1) 256 else 0;
    return if (max_rows > 0 and busy > 0) @min(max_rows, busy) else @max(max_rows, busy);
}

test "inkling2 prefill 1024: prefill_rows.cut and stepCap equal main's inline feedChunk and step arithmetic" {
    var rng = std.Random.DefaultPrng.init(0xfeed);
    for (0..20_000) |_| {
        const r = rng.random();
        var chunks: [5]u32 = undefined;
        var marks: [3]u32 = undefined;
        for (&chunks) |*x| x.* = r.uintLessThan(u32, 3000);
        for (&marks) |*x| x.* = r.uintLessThan(u32, 3000);
        if (r.boolean()) std.mem.sort(u32, &chunks, {}, std.sort.asc(u32));
        const nc = r.uintAtMost(usize, chunks.len);
        const nm = r.uintAtMost(usize, marks.len);
        const base = r.uintLessThan(usize, 2900);
        const left = r.uintAtMost(usize, 3000 - base);
        const width: u32 = if (r.boolean()) rows_.default_rows else rows_.wide_rows;
        const cap = mainCap(if (r.boolean()) 0 else r.uintAtMost(u32, 1100), r.uintAtMost(usize, 3));
        const stops = [_][]const u32{ chunks[0..nc], marks[0..nm] };
        try t.expectEqual(mainCut(base, left, width, cap, chunks[0..nc], marks[0..nm]), rows_.cut(base, left, width, cap, &stops));
    }
    for (0..1100) |max_rows| for (0..4) |count| try t.expectEqual(mainCap(@intCast(max_rows), count), rows_.stepCap(@intCast(max_rows), count));
}

test "inkling2 prefill 1024: unset keeps 256 rows on every device until verified; the flag as read still wins" {
    try t.expect(!ready.device_verified);
    const need = try ready.promptScratchBytes();
    const macs = [_]ready.Device{ .{ .apple_silicon = true, .working_set = std.math.maxInt(u64) }, .{ .apple_silicon = true, .working_set = need }, .{ .apple_silicon = true, .working_set = need - 1 }, .{ .apple_silicon = false, .working_set = std.math.maxInt(u64) }, .{ .apple_silicon = false, .working_set = 0 } };
    for (macs) |d| {
        try t.expectEqual(rows_.default_rows, ready.select(null, d));
        try t.expectEqual(rows_.step(false), ready.select(false, d));
        try t.expectEqual(rows_.step(true), ready.select(true, d));
    }
    try t.expect(ready.promotable(macs[0]) and ready.promotable(macs[1]));
    try t.expect(!ready.promotable(macs[2]) and !ready.promotable(macs[3]) and !ready.promotable(macs[4]));
}

test "inkling2 prefill 1024: a solo pass's wide cuts are consecutive 256-row cuts, with and without stops" {
    var rng = std.Random.DefaultPrng.init(0x1024);
    for (0..400) |trial| {
        const len = 1 + rng.random().uintLessThan(usize, 9000);
        var chunks: [6]u32 = undefined;
        var marks: [4]u32 = undefined;
        for (&chunks) |*x| x.* = rng.random().uintLessThan(u32, 9200);
        for (&marks) |*x| x.* = rng.random().uintLessThan(u32, 9200);
        std.mem.sort(u32, &chunks, {}, std.sort.asc(u32));
        std.mem.sort(u32, &marks, {}, std.sort.asc(u32));
        const stops = [_][]const u32{ chunks[0 .. trial % 7], marks[0 .. trial % 5] };
        const p = try plans(len, 0, 1, &stops);
        defer free(p);
        try t.expect(ready.nested(p[0], p[1]));
        try t.expectEqual(len, p[0][p[0].len - 1]);
        var at: usize = 0;
        for (p[1]) |end| {
            try t.expect(end > at and end - at <= rows_.default_rows);
            at = end;
        }
        for (stops) |list| for (list) |x| if (x > 0 and x < len) {
            try t.expect(std.mem.indexOfScalar(usize, p[0], x) != null);
        };
    }
    try t.expect(!ready.nested(&.{ 300, 600 }, &.{ 256, 512, 600 }));
}

test "inkling2 prefill 1024: beside other streams, under a 256-row cap and up to 256 tokens both widths cut the same" {
    var rng = std.Random.DefaultPrng.init(0x256);
    for (0..300) |_| {
        const len = 1 + rng.random().uintLessThan(usize, 6000);
        const marks = [_]u32{ rng.random().uintLessThan(u32, 6000), rng.random().uintLessThan(u32, 6000) };
        const sorted = if (marks[0] < marks[1]) marks else [_]u32{ marks[1], marks[0] };
        const stops = [_][]const u32{&sorted};
        inline for (.{ .{ 0, 2 }, .{ 256, 1 }, .{ 100, 1 }, .{ 1024, 3 } }) |c| {
            const p = try plans(len, c[0], c[1], &stops);
            defer free(p);
            try t.expectEqualSlices(usize, p[1], p[0]);
            try t.expectEqual(ready.Class.identical, ready.compare(p[0], p[1]).class);
        }
    }
    for (1..rows_.default_rows + 1) |len| {
        const p = try plans(len, 0, 1, &none);
        defer free(p);
        try t.expectEqualSlices(usize, p[1], p[0]);
    }
}

test "inkling2 prefill 1024: a solo pass's moved and small rows have a closed form over every length to 8192" {
    var counts: [3]usize = @splat(0);
    for (1..8193) |len| {
        const p = try plans(len, 0, 1, &none);
        defer free(p);
        const s = ready.compare(p[0], p[1]);
        const last = (len - 1) / rows_.wide_rows * rows_.wide_rows;
        const merged = len - last > rows_.default_rows;
        const tail = (len - 1) % rows_.default_rows + 1;
        try t.expectEqual(last + (if (merged) len - last else 0), s.moved_rows);
        try t.expectEqual(if (merged and tail < ready.shape_floor) tail else 0, s.small_rows);
        counts[@backingInt(s.class)] += 1;
    }
    try t.expectEqual(@as(usize, 256), counts[@backingInt(ready.Class.identical)]);
    try t.expectEqual(@as(usize, 8 * 3 * 32), counts[@backingInt(ready.Class.small_moved)]);
    try t.expectEqual(@as(usize, 8192 - 256 - 768), counts[@backingInt(ready.Class.wide_only)]);
    try t.expectEqual(ready.Shapes{ .moved_rows = 260, .small_rows = 4, .class = .small_moved }, ready.compare(&.{260}, &.{ 256, 260 }));
    try t.expectEqual(ready.Shapes{ .moved_rows = 1324, .class = .wide_only }, ready.compare(&.{ 1024, 1324 }, &.{ 256, 512, 768, 1024, 1280, 1324 }));
}

test "inkling2 prefill 1024: every row-count switch of a prompt forward sits at or under the shape floor" {
    try t.expectEqual(@as(u32, 33), ready.shape_floor);
    for ([_]u32{ dense_plan.min_rows, dense_plan.tiled_min_rows, experts.mma_rows, loop.mma_rows, st.window_rows + 1, st.batch_rows + 1, 32 + 1, ap.sliding_prompt_min_rows }) |edge| try t.expect(edge <= ready.shape_floor);
    for (1..st.max_rows + 1) |r| try t.expect(!ap.split(.{ .rows = @intCast(r), .last_pos = @intCast(r - 1) }, 1, 0));
}

test "inkling2 prefill 1024: a sliding ring keeps every key a 1024-row chunk reads; past 1025 rows a write would clobber one" {
    try t.expectEqual(@as(usize, 2048), st.sliding_ring);
    var tags: [st.sliding_ring]i64 = undefined;
    for ([_]u32{ 1, 33, 256, 1023, 1024, 1025, 1026, 2048 }) |rows| {
        var clobbered = false;
        for ([_]usize{ 0, 1, 1022, 1023, 1024, 2047, 2048, 3001, 5000 }) |first| {
            @memset(&tags, -1);
            for (first -| st.sliding_ring..first + rows) |q| tags[q % st.sliding_ring] = @intCast(q);
            for ((first + 1) -| st.sliding_window..first + rows) |k| if (tags[k % st.sliding_ring] != k) {
                clobbered = true;
            };
        }
        try t.expectEqual(!ready.ringHolds(rows), clobbered);
    }
    try t.expect(ready.ringHolds(rows_.wide_rows) and ready.ringHolds(rows_.default_rows));
    try t.expect(ready.ringHolds(rows_.wide_rows + 1) and !ready.ringHolds(rows_.wide_rows + 2) and !ready.ringHolds(0));
    try t.expectEqual(@as(usize, rows_.wide_rows), st.max_rows);
}

test "inkling2 prefill 1024: a 1024-row chunk fits the prompt scratch, staging and partial strides of every layer" {
    try t.expectEqual(@as(usize, rows_.wide_rows), st.prompt_rows);
    try t.expectEqual(st.scratchBytes(st.prompt_rows), try st.scratchBytesChecked(rows_.wide_rows));
    try t.expectError(error.Inkling2ScratchRows, st.scratchBytesChecked(rows_.wide_rows + 1));
    try t.expectEqual(st.visit_slots * (3 + rows_.wide_rows) * st.conv_row_values * 2, st.stageBytes(st.prompt_rows));
    for ([_]u32{ 1, 2, 33, 256, 1024 }) |rows| {
        var last: u32 = rows - 1;
        while (last < depth.max_context) : (last = last * 3 + 977) {
            const sliding = ap.Layer.sliding(st.sliding_window, rows);
            const tiled: ap.Layer = .{ .window = sliding.window, .ring = sliding.ring, .chunk = ap.tile_keys, .tau = false };
            for ([_]ap.Layer{ sliding, tiled }) |l| {
                try t.expect(l.ring <= st.sliding_ring);
                const stride = ap.slotsFor(l, @as(usize, last) + 1);
                try t.expect(stride <= st.max_attention_stride);
                const launch = try ap.attend(.{ .rows = rows, .last_pos = last, .prompt = l.chunk == ap.tile_keys }, l, stride, 0);
                const c1 = last / l.chunk;
                for ([_]u32{ last + 1 - rows, last - rows / 2, last }) |pos| for (launch.c0..c1 + 1) |c| {
                    if (ap.partialSlot(l, c, pos)) |slot| try t.expect(slot < stride);
                };
            }
            const global = ap.Layer.global(depth.max_context);
            const g = try ap.attend(.{ .rows = rows, .last_pos = last }, global, ap.slotsFor(global, @as(usize, last) + 1), 0);
            try t.expectEqual(ap.Path.prompt, g.path);
            try t.expect(g.partials_rh <= st.max_attention_stride);
        }
    }
}

test "inkling2 prefill 1024: a stream's state bytes have no width term, so the opt-in adds no byte" {
    for ([_]usize{ 1, 256, 1024, 60_000, depth.max_context }) |cap| try t.expectEqual(st.cacheBytes(cap), st.kvBytes(cap) + 2 * st.conv_bytes + st.taps_bytes + st.vocabulary * 4);
    try t.expect(try ready.promptScratchBytes() > try st.scratchBytesChecked(st.batch_rows));
}
