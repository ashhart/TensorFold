//! Semi-AR storage: a round's scratch rows and buffer sizes, the carry's words, and a stream's BF16 lane in bytes.
const std = @import("std");
const t = std.testing;
const abi = @import("semiar_abi.zig");
const c = @import("../semiar_config.zig");
const vocab = @import("../semiar_vocab.zig");
const head = @import("semiar_head.zig");
const storage = @import("semiar_storage.zig");

const rows_a_stream = [_]usize{ 16, 32, 48, 64, 64, 64, 64, 64 };

fn hotHead() !head.Head {
    const ids = try t.allocator.alloc(u32, vocab.size);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 1) % c.valid_vocab);
    return head.Head.hot(ids);
}

fn freeHot(h: head.Head) void {
    t.allocator.free(h.ids.?);
}

test "Semi-AR storage: a round's scratch holds 16 rows a stream up to four, then 64 rows for five to eight streams" {
    for (rows_a_stream, 1..) |rows, streams| {
        try t.expectEqual(rows, storage.scratchRows(streams));
        const s = try storage.Scratch.init(streams, head.Head.full());
        try t.expectEqual(rows, s.rows);
        try t.expectEqual(streams * c.block_size, s.drafts());
        // The widest pass fits: a continuing stream fills two blocks of eight rows, a crowded stream one at most.
        if (streams <= 4) try t.expectEqual(2 * s.drafts(), rows) else try t.expect(rows >= s.drafts());
    }
    try t.expectError(error.SemiARStorageStreams, storage.Scratch.init(0, head.Head.full()));
    try t.expectError(error.SemiARStorageStreams, storage.Scratch.init(storage.max_lanes + 1, head.Head.full()));
}

test "Semi-AR storage: one stream's buffers against the 65,536-row hot head take 10,125,056 bytes, by part" {
    const hot = try hotHead();
    defer freeHot(hot);
    const s = try storage.Scratch.init(1, hot);
    const sizes = [_]struct { part: storage.Part, bytes: usize }{
        .{ .part = .x, .bytes = 1_179_648 },     .{ .part = .y, .bytes = 1_179_648 },
        .{ .part = .y2, .bytes = 73_728 },       .{ .part = .a, .bytes = 73_728 },
        .{ .part = .dyn, .bytes = 18_432 },      .{ .part = .q_raw, .bytes = 131_072 },
        .{ .part = .k_raw, .bytes = 524_288 },   .{ .part = .v_raw, .bytes = 524_288 },
        .{ .part = .q, .bytes = 131_072 },       .{ .part = .kb, .bytes = 32_768 },
        .{ .part = .vb, .bytes = 32_768 },       .{ .part = .pm, .bytes = 32_768 },
        .{ .part = .pl, .bytes = 32_768 },       .{ .part = .pacc, .bytes = 4_194_304 },
        .{ .part = .att, .bytes = 131_072 },     .{ .part = .gate, .bytes = 221_184 },
        .{ .part = .up, .bytes = 221_184 },      .{ .part = .act, .bytes = 221_184 },
        .{ .part = .semi_emb, .bytes = 36_864 }, .{ .part = .semi_proj, .bytes = 36_864 },
        .{ .part = .mask_emb, .bytes = 4_608 },  .{ .part = .logits, .bytes = 1_048_576 },
        .{ .part = .pv, .bytes = 16_384 },       .{ .part = .pi, .bytes = 16_384 },
        .{ .part = .cand, .bytes = 1_024 },      .{ .part = .g, .bytes = 8_192 },
        .{ .part = .ids, .bytes = 64 },          .{ .part = .pos, .bytes = 64 },
        .{ .part = .key, .bytes = 64 },          .{ .part = .dummy_hot, .bytes = 64 },
    };
    try t.expectEqual(std.enums.values(storage.Part).len, sizes.len);
    var total: usize = 0;
    for (sizes) |size| {
        try t.expectEqual(size.bytes, s.bytes(size.part));
        total += size.bytes;
    }
    try t.expectEqual(@as(usize, 10_125_056), total);
    try t.expectEqual(total, s.totalBytes());
    // Only what the host writes between passes is shared storage: ids, positions, keys and the stand-in.
    for (std.enums.values(storage.Part)) |part| {
        const written = storage.shared(part);
        try t.expectEqual(part == .ids or part == .pos or part == .key or part == .dummy_hot, written);
        try t.expect(s.bytes(part) >= storage.min_bytes);
    }
}

test "Semi-AR storage: the whole head and more streams grow the scratch by their rows, drafted rows and chunks" {
    const hot = try hotHead();
    defer freeHot(hot);
    const whole = try storage.Scratch.init(1, head.Head.full());
    const one = try storage.Scratch.init(1, hot);
    // The head's own buffers grow from 32 chunks and 65,536 rows to 98 chunks and 200,058 rows; nothing else moves.
    try t.expectEqual(@as(usize, 12_344_992), whole.totalBytes());
    for (std.enums.values(storage.Part)) |part| {
        const same = part != .logits and part != .pv and part != .pi;
        try t.expectEqual(same, whole.bytes(part) == one.bytes(part));
    }
    try t.expectEqual(@as(usize, 3_200_928), whole.bytes(.logits));
    try t.expectEqual(@as(usize, 50_176), whole.bytes(.pv));
    // Four streams share 64 rows and draft 32; eight draft 64 on the same rows.
    const four = try storage.Scratch.init(4, hot);
    const eight = try storage.Scratch.init(8, hot);
    try t.expectEqual(@as(usize, 30_262_464), four.totalBytes());
    try t.expectEqual(@as(usize, 34_919_744), eight.totalBytes());
    try t.expectEqual(@as(usize, 294_912), four.bytes(.y2));
    try t.expectEqual(four.bytes(.y2), eight.bytes(.y2));
    try t.expectEqual(@as(usize, 4_194_304), four.bytes(.logits));
    try t.expectEqual(2 * four.bytes(.logits), eight.bytes(.logits));
    try t.expectEqual(@as(usize, 256), eight.bytes(.key));
    // The ingest buffers hold a chunk's rows whatever the round: 256 rows, and four taps of 2,304 values each.
    try t.expectEqual(storage.max_ingest * c.kv_width * 2, one.bytes(.k_raw));
    try t.expectEqual(storage.max_ingest * c.hidden * 2, one.bytes(.x));
    try t.expectEqual(eight.bytes(.x), one.bytes(.x));
    try t.expectEqual(c.taps.len * c.hidden * 2, storage.tap_bytes);
}

test "Semi-AR storage: a stream's carry holds every layer's 16 committed rows, then two buffers of four conv states a layer" {
    const block = c.layers_n * 2 * storage.carry_rows * c.kv_width;
    try t.expectEqual(@as(usize, 256_000), storage.carryWords());
    try t.expectEqual(@as(usize, 512_000), storage.carryWords() * 2);
    try t.expectEqual(@as(usize, 0), storage.carryWord(0, 0, 0));
    try t.expectEqual(@as(usize, storage.carry_rows * c.kv_width), storage.carryWord(0, 1, 0));
    try t.expectEqual(block, storage.carryWord(c.layers_n - 1, 1, storage.carry_rows - 1) + c.kv_width);
    try t.expectEqual(block, storage.convWord(0, 0, 0));
    try t.expectEqual(storage.convWord(0, 0, 0) + c.hidden, storage.convWord(0, 0, 1));
    try t.expectEqual(storage.convWord(0, c.layers_n - 1, 3) + c.hidden, storage.convWord(1, 0, 0));
    try t.expectEqual(storage.carryWords(), storage.convWord(1, c.layers_n - 1, 3) + c.hidden);
    // The conv carry takes the stride in BF16 words: a second pass saves row seven, a third reads row zero.
    const words: u32 = @intCast(storage.carryWords());
    const second = abi.carryArgs(2, 3, 1, c.max_blocks, words);
    const third = abi.carryArgs(2, 3, 2, c.max_blocks, words);
    try t.expectEqual(@as(u32, 256_000), second.src_stride);
    try t.expectEqual(second.src_stride, third.src_stride);
    try t.expectEqual(@as(i32, -1), second.in_buf);
    try t.expectEqual(@as(i32, 0), second.out_buf);
    try t.expectEqual(@as(i32, 0), third.in_buf);
    try t.expectEqual(@as(i32, -1), third.out_buf);
}

test "Semi-AR storage: a stream's BF16 lane is its context, a 512,000-byte carry, a 3,136-byte walk, a header and 96 bytes" {
    try t.expectEqual(@as(usize, 41_943_040), storage.laneBytes(.ring));
    try t.expectEqual(@as(usize, 512_000), storage.laneBytes(.carry));
    try t.expectEqual(@as(usize, 3_136), storage.laneBytes(.walk));
    try t.expectEqual(@as(usize, 160), storage.laneBytes(.header));
    try t.expectEqual(@as(usize, 96), storage.laneBytes(.chances));
    try t.expectEqual(@as(usize, 42_458_432), storage.laneTotalBytes());
    var total: usize = 0;
    for (std.enums.values(storage.LanePart)) |part| total += storage.laneBytes(part);
    try t.expectEqual(storage.laneTotalBytes(), total);
}
