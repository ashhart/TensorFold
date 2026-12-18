//! Mini's fp32 greedy picks and bf16 sampled draws, with optional grammar rows.
const std = @import("std");
const cuda = @import("cuda");
const ops = @import("ops.zig");
const engine = @import("loop_engine.zig");

pub fn rowWords(vocab: usize, rows: usize, masks: []const u32) !usize {
    if (rows == 0 or masks.len == 0 or masks.len % rows != 0) return error.InvalidGrammarMasks;
    const words = masks.len / rows;
    if (vocab == 0 or words < vocab / 32 + @intFromBool(vocab % 32 != 0) or
        words > std.math.maxInt(u32)) return error.InvalidGrammarMasks;
    for (0..rows) |r| {
        var any = false;
        for (0..vocab / 32) |w| any = any or masks[r * words + w] != 0;
        if (vocab % 32 != 0) any = any or
            masks[r * words + vocab / 32] & ((@as(u32, 1) << @intCast(vocab % 32)) - 1) != 0;
        if (!any) return error.InvalidGrammarMasks;
    }
    return words;
}

/// The caller's row stride can include config.json vocabulary entries absent from the output head.
pub fn putBits(b: anytype, row: usize, rows: usize, masks: []const u32) !u64 {
    const words = try rowWords(b.m.w.c.text.unpadded_vocab, rows, masks);
    if (row > engine.round_rows or rows > engine.round_rows - row) return error.InvalidGrammarMasks;
    const size = std.math.mul(usize, engine.round_rows * 4, words) catch return error.InvalidGrammarMasks;
    if (b.bits == null or b.bits.?.len < size) {
        var next = try cuda.DeviceBuffer.alloc(b.d, size);
        errdefer next.free();
        if (b.bits) |*old| {
            try b.s.synchronize();
            old.free();
        }
        b.bits = next;
    }
    const dst = b.bits.?.ptr + row * words * 4;
    try cuda.copy_source.enqueue(b.d, dst, std.mem.sliceAsBytes(masks), b.s);
    return dst;
}

pub fn pickAllowed(logits: []const f32, mask: []const u32) !u32 {
    if (mask.len < logits.len / 32 + @intFromBool(logits.len % 32 != 0))
        return error.InvalidGrammarMasks;
    var best: ?u32 = null;
    var score: f32 = -std.math.inf(f32);
    for (logits, 0..) |x, i| {
        if (!std.math.isFinite(x)) return error.NonFiniteLogits;
        if (mask[i / 32] & (@as(u32, 1) << @intCast(i % 32)) == 0) continue;
        if (best == null or x > score) {
            best = @intCast(i);
            score = x;
        }
    }
    return best orelse error.InvalidGrammarMasks;
}

fn greedy(b: anytype, logits: u64, rows: usize, at: usize, masks: []const u32) !void {
    const v = b.m.w.c.text.unpadded_vocab;
    const words = try rowWords(v, rows, masks);
    if (rows > engine.window_rows) return error.InvalidGrammarMasks;
    const host = try b.gpa.alloc(f32, v);
    defer b.gpa.free(host);
    var picked: [engine.window_rows]u32 = undefined;
    try b.s.synchronize();
    for (0..rows) |r| {
        try cuda.memory.download(b.d, logits + r * v * 4, std.mem.sliceAsBytes(host));
        picked[r] = try pickAllowed(host, masks[r * words ..][0..words]);
    }
    try cuda.copy_source.enqueue(b.d, b.tokens.ptr + at * 4, std.mem.sliceAsBytes(picked[0..rows]), b.s);
}

pub fn drawRows(b: anytype, l: anytype, logits: u64, rows: usize, position0: u64, at: usize, masks: []const u32, bit_row: usize) !void {
    const v = b.m.w.c.text.unpadded_vocab;
    if (!l.sampled) {
        if (masks.len != 0) return greedy(b, logits, rows, at, masks);
        return ops.top1(&b.k.glue, b.s, logits, rows, v, v, 0, b.m.s.t + at * 4, b.tokens.ptr + at * 4);
    }
    const words = if (masks.len != 0) try rowWords(v, rows, masks) else 0;
    try ops.tobf(&b.k.glue, b.s, logits, rows, v, v, b.logits16.ptr, v, 0, v);
    if (masks.len != 0) {
        const bits = try putBits(b, bit_row, rows, masks);
        var args: cuda.Args = .{};
        args.add(b.logits16.ptr);
        args.add(@as(u32, @intCast(v)));
        args.add(bits);
        args.add(@as(u32, @intCast(words)));
        try cuda.launch.launch(b.k.grammar_mask, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, b.s, &args);
    }
    const metadata = [4]i32{ @intCast(position0 - 1), 0, 0, 0 };
    try cuda.copy_source.enqueue(b.d, b.meta.ptr, std.mem.asBytes(&metadata), b.s);
    try b.k.draws.draw(b.s, b.logits16.ptr, v, l.rule, b.meta.ptr, 0, b.tokens.ptr + at * 4, rows, null, null);
}
