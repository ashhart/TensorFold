//! Grammar geometry, ownership and actual Mini backend routing without device arithmetic.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const Backend = @import("loop_backend.zig").Backend;
const draw = @import("loop_draw.zig");
const fixture = @import("loop_graph_fixture.zig");
const mock = @import("loop_masks_driver.zig");
const rec = @import("loop_graph_recording.zig");
const ops = @import("ops.zig");
const t = std.testing;
const a = t.allocator;
const be = lanes.backend;

const Context = struct {
    d: cuda.Driver = undefined,
    f: fixture.Fixture = undefined,
    b: Backend = undefined,
    fn init(c: *@This()) !void {
        c.d = mock.driver(&c.f.kernels);
        try c.f.init(&c.d);
        c.b = try Backend.init(a, &c.d, &c.f.model, &c.f.kernels, .{ .d = &c.d, .handle = @ptrFromInt(1) });
    }
    fn deinit(c: *@This()) void {
        c.b.s.synchronize() catch unreachable;
        c.b.deinit();
        c.f.deinit();
        mock.close(&c.d);
    }
    fn lane(c: *@This(), s: *lanes.Stream, slot: usize, sampled: bool) void {
        c.b.streams[slot] = s;
        c.b.lanes_[slot] = .{ .len = 2, .last = c.b.slot[slot][0].ptr, .rule = c.b.slot[slot][1].ptr, .sampled = sampled };
    }
};

fn masks(rows: usize, words: usize, token0: u32) ![]u32 {
    const bits = try a.alloc(u32, rows * words);
    @memset(bits, 0);
    for (0..rows) |r| {
        const token = token0 + @as(u32, @intCast(r % 8));
        bits[r * words + token / 32] |= @as(u32, 1) << @intCast(token % 32);
    }
    return bits;
}

test "Inkling grammar: config vocabulary sets row stride, invalid and padding-only rows refuse" {
    const words = 201024 / 32;
    const bits = try masks(2, words, 3);
    defer a.free(bits);
    try t.expectEqual(words, try draw.rowWords(200058, 2, bits));
    try t.expectError(error.InvalidGrammarMasks, draw.rowWords(200058, 3, bits));
    try t.expectError(error.InvalidGrammarMasks, draw.rowWords(200058, 0, bits));
    try t.expectError(error.InvalidGrammarMasks, draw.rowWords(200058, 1, &.{}));
    try t.expectError(error.InvalidGrammarMasks, draw.rowWords(200058, 1, &.{1}));
    try t.expectError(error.InvalidGrammarMasks, draw.rowWords(0, 1, &.{1}));
    try t.expectEqual(@as(usize, 1), try draw.rowWords(32, 1, &.{0x80000000}));
    try t.expectEqual(@as(usize, 2), try draw.rowWords(33, 1, &.{ 0, 1 }));
    try t.expectError(error.InvalidGrammarMasks, draw.rowWords(33, 1, &.{ 0, 2 }));
    @memset(bits, 0);
    bits[words - 1] = 1;
    bits[2 * words - 1] = 1;
    try t.expectError(error.InvalidGrammarMasks, draw.rowWords(200058, 2, bits));
}

test "Inkling grammar: putBits owns wide rows, reuses capacity and waits before growth; faults retain ownership" {
    var c: Context = .{};
    try c.init();
    defer c.deinit();
    const words = 201024 / 32;
    const bits = try masks(2, words, 3);
    defer a.free(bits);
    const first = try draw.putBits(&c.b, 7, 2, bits);
    try t.expectEqual(c.b.bits.?.ptr + 7 * words * 4, first);
    try t.expectEqualSlices(u32, bits, @as([*]const u32, @ptrFromInt(first))[0..bits.len]);
    const old = c.b.bits.?.ptr;
    _ = try draw.putBits(&c.b, 0, 2, bits);
    try t.expectEqual(old, c.b.bits.?.ptr);
    try t.expectError(error.InvalidGrammarMasks, draw.putBits(&c.b, 128, 2, bits));
    try t.expectError(error.InvalidGrammarMasks, draw.putBits(&c.b, std.math.maxInt(usize), 2, bits));
    try t.expectError(error.InvalidGrammarMasks, draw.putBits(&c.b, 0, 0, bits));
    try t.expectError(error.InvalidGrammarMasks, draw.putBits(&c.b, 0, 1, &.{}));
    const wider = try masks(1, words + 17, 4);
    defer a.free(wider);
    mock.watched = old;
    mock.synchronized = false;
    mock.fail_alloc = true;
    try t.expectError(error.NotReady, draw.putBits(&c.b, 0, 1, wider));
    try t.expectEqual(old, c.b.bits.?.ptr);
    mock.fail_alloc = false;
    mock.fail_sync = true;
    try t.expectError(error.NotReady, draw.putBits(&c.b, 0, 1, wider));
    try t.expectEqual(old, c.b.bits.?.ptr);
    mock.fail_sync = false;
    _ = try draw.putBits(&c.b, 0, 1, wider);
    try t.expect(c.b.bits.?.ptr != old);
    try t.expectEqual(@as(usize, 0), mock.unordered);
}

test "Inkling grammar: greedy keeps fp32 distinctions, lower-id ties, signed zero and rejects exceptional logits" {
    try t.expectEqual(@as(u32, 2), try draw.pickAllowed(&.{ 100, 2.0001, 2.0002 }, &.{6}));
    try t.expectEqual(@as(u32, 1), try draw.pickAllowed(&.{ 100, 2, 2 }, &.{6}));
    try t.expectEqual(@as(u32, 0), try draw.pickAllowed(&.{ -0.0, 0.0 }, &.{3}));
    try t.expectError(error.InvalidGrammarMasks, draw.pickAllowed(&.{1}, &.{0}));
    try t.expectError(error.InvalidGrammarMasks, draw.pickAllowed(&.{1}, &.{}));
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |x|
        try t.expectError(error.NonFiniteLogits, draw.pickAllowed(&.{ x, 1 }, &.{2}));
}

test "Inkling grammar: actual firstMasked draws greedy and sampled and publishes structures support" {
    var c: Context = .{};
    try c.init();
    defer c.deinit();
    var s = std.mem.zeroes(lanes.Stream);
    c.lane(&s, 0, false);
    const bits = try masks(1, 201024 / 32, 5);
    defer a.free(bits);
    const logits: [*]f32 = @ptrFromInt(c.b.slot[0][0].ptr);
    logits[0] = 100;
    logits[5] = 2.0002;
    const backend = c.b.backend();
    try t.expect(backend.vtable.first_masked != null);
    const greedy = try backend.vtable.first_masked.?(backend.ptr, &s, 2, bits);
    try t.expectEqual(@as(u32, 5), try backend.vtable.read(backend.ptr, greedy));
    try t.expect(c.b.bits == null);
    c.b.lanes_[0].?.sampled = true;
    const sampled = try backend.vtable.first_masked.?(backend.ptr, &s, 2, bits);
    try t.expectEqual(@as(u32, 5), try backend.vtable.read(backend.ptr, sampled));
    try t.expectEqual(@as(usize, 1), mock.mask_calls);
    try t.expectEqual(@as(usize, 1), mock.draw_calls);
    try t.expectEqual(@as(u32, 201024 / 32), mock.mask_words[0]);
    try t.expectEqual(@as(u32, 1), mock.mask_rows[0]);
    try t.expectEqual(c.b.logits16.ptr, mock.draws[0].logits);
    try t.expectEqual(@as(u32, 200058), mock.draws[0].vocab);
    try t.expectEqual(c.b.slot[0][1].ptr, mock.draws[0].rule);
    try t.expectEqual(c.b.meta.ptr, mock.draws[0].meta);
    try t.expectEqual(c.b.tokens.ptr + sampled * 4, mock.draws[0].out);
    try t.expectEqual(@as(i32, 0), mock.draws[0].offset);
    try t.expectEqual(@as(u64, 0), mock.draws[0].prob);
    try t.expectEqual(@as(i32, 1), mock.draws[0].position);
    try t.expectEqual(@as(usize, 1), mock.draws[0].mask_calls);
    const before = c.b.next;
    try t.expectError(error.InvalidGrammarMasks, backend.vtable.first_masked.?(backend.ptr, &s, 2, &.{1}));
    try t.expectEqual(before, c.b.next);
}

test "Inkling grammar: actual verify handles single, chained and batched windows with distinct wide row strides" {
    const cases = [_][]const usize{ &.{1}, &.{3}, &.{ 1, 3 }, &.{ 16, 16, 16, 16, 16, 16, 16, 16 } };
    for (cases) |widths| {
        var c: Context = .{};
        try c.init();
        defer c.deinit();
        var streams: [8]lanes.Stream = @splat(std.mem.zeroes(lanes.Stream));
        var windows: [8]be.Window = undefined;
        var results: [8]be.Verified = undefined;
        var positions: [8][16]u64 = undefined;
        var tokens: [8][16]u32 = undefined;
        var sampled: [8][16]u32 = undefined;
        var drafts: [8][16]u32 = undefined;
        var bits: [8][]u32 = undefined;
        var held: usize = 0;
        defer for (bits[0..held]) |row| a.free(row);
        for (widths, 0..) |n, i| {
            c.lane(&streams[i], i, i % 2 == 0);
            for (0..n) |r| {
                positions[i][r] = 3 + r;
                tokens[i][r] = @intCast(40 + i + r);
            }
            bits[i] = try masks(n, 201024 / 32 + i * 17, @intCast(3 + i));
            held += 1;
            windows[i] = .{ .stream = &streams[i], .pending = 1, .held = 0, .parents = null, .tokens = tokens[i][0 .. n - 1], .positions = positions[i][0..n], .masks = bits[i] };
            results[i] = .{ .sampled = sampled[i][0..n], .drafts = drafts[i][0 .. n - 1] };
        }
        try c.b.backend().vtable.verify(&c.b, windows[0..widths.len], results[0..widths.len]);
        var mask_call: usize = 0;
        for (widths, 0..) |n, i| {
            for (sampled[i][0..n], 0..) |token, r| try t.expectEqual(@as(u32, @intCast(3 + i + r % 8)), token);
            try t.expectEqualSlices(u32, tokens[i][0 .. n - 1], drafts[i][0 .. n - 1]);
            try t.expectEqual(2 + n, c.b.lanes_[i].?.len);
            if (i % 2 == 0) {
                try t.expectEqual(@as(u32, @intCast(201024 / 32 + i * 17)), mock.mask_words[mask_call]);
                try t.expectEqual(@as(u32, @intCast(n)), mock.mask_rows[mask_call]);
                try t.expectEqual(mask_call + 1, mock.draws[mask_call].mask_calls);
                try t.expectEqual(@as(i32, 2), mock.draws[mask_call].position);
                try t.expectEqual(c.b.slot[i][1].ptr, mock.draws[mask_call].rule);
                mask_call += 1;
            }
        }
        try t.expectEqual(mask_call, mock.mask_calls);
        try t.expectEqual(mask_call, mock.draw_calls);
    }
}

test "Inkling grammar: malformed verify masks refuse before any forward launch" {
    var c: Context = .{};
    try c.init();
    defer c.deinit();
    var s = std.mem.zeroes(lanes.Stream);
    c.lane(&s, 0, false);
    var picked: [1]u32 = undefined;
    const w: be.Window = .{ .stream = &s, .pending = 1, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{3}, .masks = &.{1} };
    var result = [_]be.Verified{.{ .sampled = &picked, .drafts = &.{} }};
    try t.expectError(error.InvalidGrammarMasks, c.b.backend().vtable.verify(&c.b, &.{w}, &result));
    try t.expectEqual(@as(usize, 0), rec.executed.n);
    try t.expectEqual(@as(usize, 2), c.b.lanes_[0].?.len);
}

fn baseline(b: *Backend, sampled: bool, logits: u64, rows: usize, position: u64, at: usize) !void {
    const v = b.m.w.c.text.unpadded_vocab;
    if (!sampled) return ops.top1(&b.k.glue, b.s, logits, rows, v, v, 0, b.m.s.t + at * 4, b.tokens.ptr + at * 4);
    try ops.tobf(&b.k.glue, b.s, logits, rows, v, v, b.logits16.ptr, v, 0, v);
    const metadata = [4]i32{ @intCast(position - 1), 0, 0, 0 };
    try cuda.copy_source.enqueue(b.d, b.meta.ptr, std.mem.asBytes(&metadata), b.s);
    try b.k.draws.draw(b.s, b.logits16.ptr, v, b.slot[0][1].ptr, b.meta.ptr, 0, b.tokens.ptr + at * 4, rows, null, null);
}

test "Inkling grammar: empty masks preserve every unmasked draw launch byte and metadata" {
    var c: Context = .{};
    try c.init();
    defer c.deinit();
    for ([_]bool{ false, true }) |sampled| for ([_]usize{ 1, 3, 16 }) |n| {
        rec.executed = .{};
        try baseline(&c.b, sampled, c.f.model.s.logits, n, 33, 7);
        const want = rec.executed;
        const meta = @as(*const [4]i32, @ptrFromInt(c.b.meta.ptr)).*;
        rec.executed = .{};
        try draw.drawRows(&c.b, &.{ .sampled = sampled, .rule = c.b.slot[0][1].ptr }, c.f.model.s.logits, n, 33, 7, &.{}, 0);
        try t.expectEqual(want.n, rec.executed.n);
        try t.expectEqualSlices([32]u8, want.words[0..want.n], rec.executed.words[0..rec.executed.n]);
        if (sampled) try t.expectEqual(meta, @as(*const [4]i32, @ptrFromInt(c.b.meta.ptr)).*);
        try t.expect(c.b.bits == null);
        try t.expectEqual(@as(usize, 0), mock.mask_calls);
    };
}
