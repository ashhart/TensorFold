//! Scratch allocation and exact receiving-base tokenization checks.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const reference = @import("tokenizer_scratch_ref.zig");
const a = std.testing.allocator;
const eq = std.testing.expectEqual;

fn put(tok: *Tokenizer, piece: []const u8, id: u32) !void {
    if (tok.piece_to_id.getPtr(piece)) |p| {
        p.* = id;
        return;
    }
    const key = try a.dupe(u8, piece);
    errdefer a.free(key);
    try tok.piece_to_id.put(a, key, id);
}

fn fixture() !Tokenizer {
    var tok = Tokenizer{ .a = a, .vocab_size = 512, .id_to_bytes = try a.alloc([]u8, 512) };
    @memset(tok.id_to_bytes, &.{});
    errdefer tok.deinit();
    tok.initByteTables();
    tok.is_metaspace = false;
    for (0..256) |b| {
        tok.byte_token_id[b] = @intCast(b);
        try put(&tok, tok.byte_to_u8[b][0..tok.byte_to_len[b]], @intCast(b));
    }
    try put(&tok, "\xE2\x96\x81", 256);
    try put(&tok, "aa", 257);
    try put(&tok, "aaa", 258);
    try put(&tok, "aaaa", 259);
    try put(&tok, "ab", 260);
    try put(&tok, "bc", 261);
    try put(&tok, "abc", 262);
    try put(&tok, "\xE2\x96\x81a", 263);
    try tok.merges.put(a, pair('a', 'a'), 0);
    try tok.merges.put(a, pair(257, 'a'), 1);
    try tok.merges.put(a, pair('a', 257), 1);
    try tok.merges.put(a, pair(258, 'a'), 2);
    try tok.merges.put(a, pair('a', 'b'), 3);
    try tok.merges.put(a, pair('b', 'c'), 3);
    try tok.merges.put(a, pair(260, 'c'), 4);
    try tok.merges.put(a, pair(256, 'a'), 5);
    return tok;
}

fn pair(left: u32, right: u32) u64 {
    return (@as(u64, left) << 32) | right;
}

fn optimized(tok: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
    try tok.encodeChunkBpe(alloc, text, out);
}

fn legacy(tok: *const Tokenizer, alloc: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
    try reference.encodeChunkBpe(tok, alloc, text, out);
}

fn compare(tok: *const Tokenizer, text: []const u8) !void {
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    try got.append(a, 0xDEADBEEF);
    try want.append(a, 0xDEADBEEF);
    try optimized(tok, a, text, &got);
    try legacy(tok, a, text, &want);
    try std.testing.expectEqualSlices(u32, want.items, got.items);
}

test "tokenizer safety: scratch short chunks accept an allocator rejecting all heap work" {
    var tok = try fixture();
    defer tok.deinit();
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try out.ensureTotalCapacity(a, 1024);
    var rejecting = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    for ([_][]const u8{ "", "a", "aa", "aaaa", "abcd", " aaaa", "\x00\x80\xFF", "\xC3\xA9a", "abc\n\t" }) |text| {
        try optimized(&tok, rejecting.allocator(), text, &out);
    }
    try eq(@as(usize, 0), rejecting.allocations);
    try std.testing.expect(!rejecting.has_induced_failure);
}

test "tokenizer safety: scratch removes exactly two per-chunk heap allocations" {
    var tok = try fixture();
    defer tok.deinit();
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    try got.ensureTotalCapacity(a, 128);
    try want.ensureTotalCapacity(a, 128);
    var old_count = std.testing.FailingAllocator.init(a, .{});
    var new_count = std.testing.FailingAllocator.init(a, .{});
    try legacy(&tok, old_count.allocator(), "abcd", &want);
    try optimized(&tok, new_count.allocator(), "abcd", &got);
    try std.testing.expectEqualSlices(u32, want.items, got.items);
    try eq(@as(usize, 2), old_count.allocations);
    try eq(@as(usize, 0), new_count.allocations);
    try eq(old_count.allocated_bytes, old_count.freed_bytes);
}

test "tokenizer safety: scratch tokens match base across stack edges and arbitrary bytes" {
    var tok = try fixture();
    defer tok.deinit();
    const sizes = [_]usize{ 0, 1, 2, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513, 2048 };
    var state: u64 = 2026;
    for (sizes) |n| {
        const input = try a.alloc(u8, n);
        defer a.free(input);
        for (0..4) |mode| {
            for (input, 0..) |*b, i| {
                state = state *% 6364136223846793005 +% 1442695040888963407;
                b.* = switch (mode) {
                    0 => 'a',
                    1 => " abc\n\t"[i % 6],
                    2 => @truncate(state >> 40),
                    else => @truncate(i),
                };
            }
            const unchanged = try a.dupe(u8, input);
            defer a.free(unchanged);
            for ([_]bool{ false, true }) |prefix| {
                tok.add_prefix_space = prefix;
                try compare(&tok, input);
            }
            try std.testing.expectEqualSlices(u8, unchanged, input);
        }
    }
}

test "tokenizer safety: scratch preserves leftmost ties, missing-piece breaks and sentinel ranks" {
    var tok = try fixture();
    defer tok.deinit();
    tok.add_prefix_space = false;
    for ([_][]const u8{ "aaa", "abc", "aaaaaaa", "\xE2\x96\x81a", "\xFF\xE2", "\x00\x00" }) |s| try compare(&tok, s);
    try tok.merges.put(a, pair('c', 'e'), 0);
    try compare(&tok, "ceaaaa");
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    try optimized(&tok, a, "ceaaaa", &out);
    try std.testing.expectEqualSlices(u32, &.{ 'c', 'e', 'a', 'a', 'a', 'a' }, out.items);
    try tok.merges.put(a, pair('c', 'e'), std.math.maxInt(u32));
    try compare(&tok, "ceaaaa");
}

test "tokenizer safety: scratch large inputs keep the original heap fallback and release it" {
    var tok = try fixture();
    defer tok.deinit();
    const text: [1024]u8 = @splat('~');
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    try got.ensureTotalCapacity(a, text.len + 4);
    try want.ensureTotalCapacity(a, text.len + 4);
    var old_count = std.testing.FailingAllocator.init(a, .{});
    var new_count = std.testing.FailingAllocator.init(a, .{});
    try legacy(&tok, old_count.allocator(), &text, &want);
    try optimized(&tok, new_count.allocator(), &text, &got);
    try std.testing.expectEqualSlices(u32, want.items, got.items);
    try std.testing.expect(old_count.allocations > 0);
    try eq(old_count.allocations, new_count.allocations);
    try eq(new_count.allocated_bytes, new_count.freed_bytes);
}

fn allocationCase(alloc: std.mem.Allocator, tok: *const Tokenizer, text: []const u8) !void {
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(alloc);
    try out.append(alloc, 0xDEADBEEF);
    try optimized(tok, alloc, text, &out);
    try eq(@as(u32, 0xDEADBEEF), out.items[0]);
}

test "tokenizer safety: scratch and output clean up at every allocation refusal" {
    var tok = try fixture();
    defer tok.deinit();
    const long: [512]u8 = @splat('a');
    try std.testing.checkAllAllocationFailures(a, allocationCase, .{ &tok, "abcd" });
    try std.testing.checkAllAllocationFailures(a, allocationCase, .{ &tok, &long });
}

test "tokenizer safety: scratch full plain-text tokenization retains base chunk boundaries" {
    var tok = try fixture();
    defer tok.deinit();
    const input = " aaaa abc 123456\n\t\xC3\xA9 \x00\x80..";
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    try tok.encodePlain(a, input, &got);
    var pos: usize = 0;
    while (pos < input.len) {
        const end = @import("tokenizer_pretoken.zig").nextPreToken(input, pos, tok.max_digit_run);
        try legacy(&tok, a, input[pos..end], &want);
        pos = end;
    }
    try std.testing.expectEqualSlices(u32, want.items, got.items);
}
