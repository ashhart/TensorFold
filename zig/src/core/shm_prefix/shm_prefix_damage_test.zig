//! A segment whose bytes are wrong: whatever part is damaged, nothing of it is handed out and nothing waits.
const std = @import("std");
const shm = @import("root.zig");
const rig = @import("shm_prefix_test.zig");
const abi = shm.abi;
const Prompt = rig.Prompt;
const Rig = rig.Rig;
const expectAt = rig.expectAt;
const page_bytes = rig.page_bytes;
const page_tokens = rig.page_tokens;
const shape = rig.shape;
const t = std.testing;
const unit = rig.unit;

/// Turns one bit of a sealed extent over, or turns it back.
fn flip(r: *const Rig, owner: u64, serial: u64, at: u64) !void {
    var byte: [1]u8 = .{0};
    try r.swap(owner, serial, at, &byte);
    byte[0] ^= 1;
    try r.swap(owner, serial, at, &byte);
}

fn with(h: abi.Header, comptime field: []const u8, value: anytype) abi.Header {
    var x = h;
    @field(x, field) = value;
    return x;
}

test "shm prefix: an index of another layout, version, byte order, shape or length is refused" {
    const good: abi.Header = .{ .slots = 64, .page_tokens = page_tokens, .lookahead = 1, .groups = 1, .page_bytes = page_bytes, .owner = 9, .identity = @splat(7) };
    const size = abi.indexBytes(64);
    try abi.checkHeader(&good, size, shape);
    const Case = struct { abi.Refusal, abi.Header };
    for ([_]Case{
        .{ error.SharedMagic, with(good, "magic", "TFSHPFX2".*) },
        .{ error.SharedByteOrder, with(good, "byte_order", 0x04030201) },
        .{ error.SharedVersion, with(good, "version", abi.version + 1) },
        .{ error.SharedLayout, with(good, "header_bytes", 64) },
        .{ error.SharedLayout, with(good, "slot_bytes", 136) },
        .{ error.SharedLayout, with(good, "slots", 128) },
        .{ error.SharedLayout, with(good, "slots", 63) },
        .{ error.SharedLayout, with(good, "slots", 0) },
        .{ error.SharedLayout, with(good, "slots", 1 << 31) },
        .{ error.SharedLayout, with(good, "owner", 0) },
        .{ error.SharedLayout, with(good, "reserved", .{ 0, 0, 0, 0, 1 }) },
        .{ error.SharedShape, with(good, "page_tokens", 8) },
        .{ error.SharedShape, with(good, "lookahead", 0) },
        .{ error.SharedShape, with(good, "groups", 2) },
        .{ error.SharedShape, with(good, "page_bytes", 128) },
        .{ error.SharedShape, with(good, "identity", @as(abi.Name, @splat(8))) },
    }) |case| try t.expectError(case[0], abi.checkHeader(&case[1], size, shape));
    for ([_]u64{ 0, 128, size - 1, size + 1 }) |bytes| try t.expectError(error.SharedLayout, abi.checkHeader(&good, bytes, shape));
}

test "shm prefix: payload bounds hold for every offset and length, overflow included" {
    const top = std.math.maxInt(u64);
    try t.expect(abi.inside(unit, 1, unit + 1) and abi.inside(unit, unit, 2 * unit) and abi.inside(2 * unit, 5, 2 * unit + 5));
    for ([_][3]u64{
        .{ 0, 1, 4 * unit },           .{ unit, 0, 4 * unit },         .{ unit + 1, 1, 4 * unit }, .{ unit, 1, unit },
        .{ unit, unit + 1, 2 * unit }, .{ 2 * unit, 1, 2 * unit - 1 }, .{ unit, top, 4 * unit },   .{ top - unit + 1, unit, 4 * unit },
        .{ top - unit + 1, top, top }, .{ unit, top - unit + 1, top }, .{ 4 * unit, 1, 4 * unit },
    }) |x| try t.expect(!abi.inside(x[0], x[1], x[2]));
    try t.expectEqual(@as(?u64, 16 + 8 + 32), abi.cutBytes(5, 1));
    try t.expectEqual(@as(?u64, 16), abi.cutBytes(0, 0));
    for ([_][2]u64{ .{ top, 0 }, .{ top - 7, 1 }, .{ 0, top }, .{ 16, top / 32 }, .{ top - 40, 1 } }) |x| try t.expectEqual(@as(?u64, null), abi.cutBytes(x[0], x[1]));
}

test "shm prefix: a segment whose header or owner is wrong is not mapped, and comes in once it is right" {
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(16);
    defer p.close();
    const reader = try r.reader();
    defer reader.close();
    var prompt = Prompt.of("abcdefgh");
    try prompt.publish(p, 8);
    // The version, the slot count and the owner, each through the publisher's own mapping.
    for ([_]usize{ 8, 24, 48 }) |at| {
        const strict = try shm.Reader.open(t.allocator, r.root, shape);
        defer strict.close();
        p.map[at] ^= 1;
        try strict.refresh();
        try t.expectEqual(@as(usize, 0), strict.peers.items.len);
        try t.expectEqual(@as(u64, 1), strict.counts.refused);
        try expectAt(strict, &prompt, 0, null);
        p.map[at] ^= 1;
        try strict.refresh();
        try t.expectEqual(@as(u64, 0), strict.counts.refused);
        try expectAt(strict, &prompt, 0, 8);
    }
    var other = shape;
    other.page_bytes = 128;
    const stranger = try shm.Reader.open(t.allocator, r.root, other);
    defer stranger.close();
    try stranger.refresh();
    try t.expectEqual(@as(u64, 1), stranger.counts.refused);
}

test "shm prefix: a damaged page, record or extent header is never handed out" {
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(16);
    defer p.close();
    const reader = try r.reader();
    defer reader.close();
    var prompt = Prompt.of("abcdefgh");
    try prompt.publish(p, 8);
    {
        try flip(&r, p.owner, 1, unit + 5);
        var l = (try reader.find(prompt.path(), 0)).?;
        defer l.release();
        try t.expectError(error.SharedDamaged, l.page(0));
        _ = try l.page(1);
        try flip(&r, p.owner, 1, unit + 5);
        try prompt.verify(&l);
    }
    // While its owner could still write an extent, its bytes are not fixed.
    try r.chmod(p.owner, 1, 0o600);
    try expectAt(reader, &prompt, 0, null);
    try r.chmod(p.owner, 1, 0o400);
    // The extent holds two pages, the blob and the record; the record holds its head, the state and three refs.
    const record = 4 * unit;
    for ([_]u64{ 0, 8, 12, 16, 24, 32, 40, record, record + 8, record + 16, record + 24, record + 119 }) |at| {
        const before = reader.counts.damaged;
        try flip(&r, p.owner, 1, at);
        try expectAt(reader, &prompt, 0, null);
        try t.expectEqual(before + 1, reader.counts.damaged);
        try flip(&r, p.owner, 1, at);
        try expectAt(reader, &prompt, 0, 8);
    }
}

test "shm prefix: refs outside their extent, or to one that is gone, refuse the cut before a byte is read" {
    const top = std.math.maxInt(u64);
    for ([_]abi.Ref{
        .{ .extent = 1, .offset = 0, .bytes = 64, .sum = 0 },
        .{ .extent = 1, .offset = unit + 8, .bytes = 8, .sum = 0 },
        .{ .extent = 1, .offset = unit, .bytes = top, .sum = 0 },
        .{ .extent = 1, .offset = 64 * unit, .bytes = 1, .sum = 0 },
        .{ .extent = 1, .offset = top - unit + 1, .bytes = unit, .sum = 0 },
        .{ .extent = 9, .offset = unit, .bytes = 64, .sum = 0 },
        .{ .extent = 0, .offset = unit, .bytes = 64, .sum = 0 },
    }) |bad| {
        var r = try Rig.open();
        defer r.close();
        const p = try r.publisher(16);
        defer p.close();
        const reader = try r.reader();
        defer reader.close();
        var prompt = Prompt.of("abcd");
        {
            var d = try p.draft(page_bytes);
            errdefer d.abort();
            try d.page(&prompt.names[0], null, 4, &rig.content(&prompt.names[0]));
            d.refs.items[0] = bad;
            try d.commit(&Prompt.cut(&prompt, 4).?, &prompt.names[0], 4, "state");
        }
        try expectAt(reader, &prompt, 0, null);
        try t.expectEqual(@as(u64, 1), reader.counts.damaged + reader.counts.gone);
        try t.expectEqual(@as(u64, @intFromBool(bad.extent != 1)), reader.counts.gone);
    }
}

test "shm prefix: a slot its writer left half done hides what it names, and no reader waits for it" {
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(16);
    defer p.close();
    const reader = try r.reader();
    defer reader.close();
    var prompt = Prompt.of("abcdefgh");
    try prompt.publish(p, 4);
    try prompt.publish(p, 8);
    for (p.slots) |*s| if (s.kind != abi.free and s.at == 8) {
        s.gen += 1;
        try expectAt(reader, &prompt, 0, 4);
        s.gen += 1;
        try expectAt(reader, &prompt, 0, 8);
    };
}

test "shm prefix: a slot whose place in the tree is wrong is passed over" {
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(16);
    defer p.close();
    const reader = try r.reader();
    defer reader.close();
    var prompt = Prompt.of("abcdefgh");
    try prompt.publish(p, 8);
    for (p.slots) |*s| if (s.kind != abi.free) {
        const was = s.*;
        for (0..if (was.kind == abi.page) 3 else 1) |case| {
            var bad = was;
            switch (case) {
                0 => bad.at += page_tokens,
                1 => bad.parent += 1,
                else => bad.bytes -= 1,
            }
            shm.seqlock.store(abi.Slot, s, bad);
            try expectAt(reader, &prompt, 0, null);
        }
        shm.seqlock.store(abi.Slot, s, was);
        try expectAt(reader, &prompt, 0, 8);
    };
}

test "shm prefix: a record that says more or less than it holds is refused, though its sum is right" {
    const top = std.math.maxInt(u64);
    var r = try Rig.open();
    defer r.close();
    const p = try r.publisher(16);
    defer p.close();
    const reader = try r.reader();
    defer reader.close();
    var prompt = Prompt.of("abcd");
    try prompt.publish(p, 4);
    const slot = for (p.slots) |*s| {
        if (s.kind == abi.cut) break s;
    } else return error.NoCut;
    const was = slot.*;
    // The head, "state" padded to 8, then the refs of one page and of the blob.
    var good: [16 + 8 + 2 * 32]u8 = @splat(0);
    try t.expectEqual(@as(u64, good.len), was.bytes);
    try r.swap(p.owner, 1, was.offset, &good);
    for ([_]abi.CutHead{
        .{ .state = 13, .refs = 2 },  .{ .state = 5, .refs = 3 },   .{ .state = 5, .refs = 1 },
        .{ .state = top, .refs = 2 }, .{ .state = 5, .refs = top }, .{ .state = 0, .refs = top / 32 },
    }, 1..) |head, n| {
        var bad = good;
        @memcpy(bad[0..16], std.mem.asBytes(&head));
        var x = was;
        x.sum = abi.sum(&bad);
        try r.swap(p.owner, 1, was.offset, &bad);
        shm.seqlock.store(abi.Slot, slot, x);
        try expectAt(reader, &prompt, 0, null);
        try t.expectEqual(@as(u64, n), reader.counts.damaged);
    }
    try r.swap(p.owner, 1, was.offset, &good);
    shm.seqlock.store(abi.Slot, slot, was);
    try expectAt(reader, &prompt, 0, 4);
}
