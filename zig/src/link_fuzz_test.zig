//! Every peer-frame decoder on mutants of a valid frame: prefixes, byte flips and fields at their most, under a cap.
const std = @import("std");
const wire = @import("fabric/wire.zig");
const packet = @import("fabric/packet.zig");
const stage = @import("fabric/stage/frame.zig");
const manifest = @import("fabric/manifest.zig");
const round = @import("cluster/round.zig");
const rank_wire = @import("families/flashnext/cuda_rank_wire.zig");
const exchange = @import("cluster/exchange.zig");
const decoder = @import("fabric/decoder.zig");
const canon = @import("canon");
const t = std.testing;

/// What one decode may allocate: every frame here is a few hundred bytes, so a refusal costs far less.
const cap = 1 << 20;

const Cap = @import("fabric/tp/alloc_cap.zig").Cap;

/// The decoders, each over one candidate frame; an allocating one runs in an arena under `Cap`.
const Decoder = enum {
    wire,
    packet,
    stage,
    rank_wire,
    round,
    manifest,
    parts, // an exchange message beside a fixed one, decoded and then reduced, as allReduce does
    parts_b, // the same with the fixed message fuzzed instead, so both sides of the exchange are reached
    frames, // a KV handoff DATA header unpacked, then checked against its layer

    /// Whether `b` decoded; an allocation past the cap fails the test, a refusal does not.
    fn run(d: Decoder, b: []const u8) !bool {
        var l: Cap = .{ .left = cap };
        var arena: std.heap.ArenaAllocator = .init(l.allocator());
        defer arena.deinit();
        const a = arena.allocator();
        const ok = switch (d) {
            .wire => wire.unpack(b) == .ok,
            .packet => if (packet.Frame.decode(b, 16)) |_| true else |_| false,
            .stage => b.len == stage.size and if (stage.decode(b[0..stage.size], 1 << 20)) |_| true else |_| false,
            .rank_wire => b.len == 40 and if (rank_wire.Header.decode(b[0..40])) |_| true else |_| false,
            .round => if (round.decode(a, b)) |_| true else |e| if (e == error.OutOfMemory) return error.OverAllocated else false,
            .manifest => if (manifest.parse(a, b)) |_| true else |e| if (e == error.OutOfMemory) return error.OverAllocated else false,
            .parts => if (exchange.decodeParts(a, &.{ b, &part_b }, 2, 4)) |got| blk: {
                var out: [2]f32 = undefined;
                canon.reduce(4, got, &out); // parts that do not tile 4 units never get here
                break :blk true;
            } else |e| if (e == error.OutOfMemory) return error.OverAllocated else false,
            .parts_b => if (exchange.decodeParts(a, &.{ &part_a, b }, 2, 4)) |got| blk: {
                var out: [2]f32 = undefined;
                canon.reduce(4, got, &out);
                break :blk true;
            } else |e| if (e == error.OutOfMemory) return error.OverAllocated else false,
            .frames => switch (wire.unpack(b)) {
                .ok => |h| decoder.frameFits(&frame_layer, 2, h),
                .bad => false,
            },
        };
        if (l.over) return error.OverAllocated;
        return ok;
    }
};

/// One exchange part of 2 floats a message: count, [begin, end), data; the fixed second half of 4 units.
fn partMsg(begin: u32, end: u32) [4 + 8 + 8]u8 {
    var m: [4 + 8 + 8]u8 = @splat(0);
    std.mem.writeInt(u32, m[0..4], 1, .little);
    std.mem.writeInt(u32, m[4..8], begin, .little);
    std.mem.writeInt(u32, m[8..12], end, .little);
    return m;
}
const part_b = partMsg(2, 4);
const part_a = partMsg(0, 2);

/// A layer of 4 rows of 16 bytes: the handoff seed's frame carries rows 2..4 of it.
const frame_layer: manifest.Layer = .{ .index = 0, .kind = .attention, .shape = &.{ 4, 8 }, .dims = &.{ .block, .head_dim }, .dtype = .bfloat16 };

/// Every mutant of `seed` through `d`: prefixes, bytes at 0x00, 0xFF and flipped, aligned 4- and 8-byte fields at most.
fn fuzz(d: Decoder, seed: []const u8) !usize {
    try t.expect(try d.run(seed)); // the valid frame is accepted
    var b = try t.allocator.dupe(u8, seed);
    defer t.allocator.free(b);
    var n: usize = 0;
    for (0..seed.len) |len| {
        _ = try d.run(seed[0..len]);
        n += 1;
    }
    for (0..seed.len) |i| for ([_]u8{ 0, 0xff, seed[i] ^ 1 }) |v| {
        b[i] = v;
        _ = try d.run(b);
        b[i] = seed[i];
        n += 1;
    };
    for ([_]usize{ 4, 8 }) |w| {
        var at: usize = 0;
        while (at + w <= seed.len) : (at += w) {
            @memset(b[at..][0..w], 0xff);
            _ = try d.run(b);
            @memcpy(b[at..][0..w], seed[at..][0..w]);
            n += 1;
        }
    }
    return n;
}

test "link fuzz: every peer-frame decoder takes its valid frame and survives every mutant within its cap" {
    var data: [wire.header_bytes + 8]u8 = @splat(3);
    data[0..wire.header_bytes].* = wire.pack(.{ .kind = .data, .handoff = @splat(1), .frame = 1, .frames = 2, .rows = 1, .nbytes = 8 });
    const frame: packet.Frame = .{ .kind = .boot_rows, .source = 0, .destination = 1, .round = 1, .rows = 2, .columns = 4 };
    const rows = stage.encode(.{ .kind = .rows, .round = 1, .rows = 2, .bytes = 64 });
    const header = try (rank_wire.Header{ .kind = .forward, .sequence = 1, .object = 2, .arg = 3, .bytes = 16 }).encode();
    const command = try round.encode(t.allocator, .{ .kind = .round, .number = 3, .keeps = &.{.{ .slot = 1, .len = 4 }}, .releases = &.{2}, .rows = &.{.{ .slot = 1, .token = 5, .index = 4, .sample = false }} });
    defer t.allocator.free(command);
    const layers = [_]manifest.Layer{.{ .index = 0, .kind = .attention, .shape = &.{ 2, 2, 8 }, .dims = &.{ .block, .head, .kv_head_dim }, .dtype = .bfloat16, .heads = 2, .total_heads = 2, .head_size = 8 }};
    const m: manifest.Manifest = .{ .handoff = @splat(0xab), .model = "m", .prompt_tokens = 16, .first_token = 0, .token_sha256 = wire.tokenSha256(&.{1}), .block_size = 16, .tp_rank = 0, .tp_size = 1, .layers = &layers, .frames = 1 };
    var json: std.Io.Writer.Allocating = .init(t.allocator);
    defer json.deinit();
    try manifest.write(m, &json.writer);
    var total: usize = 0;
    total += try fuzz(.wire, &data);
    total += try fuzz(.packet, &(try frame.encode(16)));
    total += try fuzz(.stage, &rows);
    total += try fuzz(.rank_wire, &header);
    total += try fuzz(.round, command);
    total += try fuzz(.manifest, json.written());
    // the two checks #5840 added: parts that must tile, and a frame's rows whose sum or product must not wrap
    total += try fuzz(.parts, &part_a);
    total += try fuzz(.parts_b, &part_b);
    var handoff: [wire.header_bytes + 32]u8 = @splat(5);
    handoff[0..wire.header_bytes].* = wire.pack(.{ .kind = .data, .handoff = @splat(1), .frames = 1, .row_start = 2, .rows = 2, .nbytes = 32 });
    total += try fuzz(.frames, &handoff);
    try t.expect(total > 2000);
}

test "cluster exchange: a part off its own size's boundary is refused, one on it is taken" {
    var refused: std.heap.ArenaAllocator = .init(t.allocator);
    defer refused.deinit();
    // [1, 3) has the right 2-unit size but starts off a 2-unit boundary, so the tree cannot hold it
    const off = partMsg(1, 3);
    try t.expectError(error.Corrupt, exchange.decodeParts(refused.allocator(), &.{ &off, &part_b }, 2, 4));
    var taken: std.heap.ArenaAllocator = .init(t.allocator);
    defer taken.deinit();
    const parts = try exchange.decodeParts(taken.allocator(), &.{ &part_a, &part_b }, 2, 4);
    try t.expectEqual(@as(usize, 2), parts.len);
    try t.expectEqual(canon.Range{ .begin = 0, .end = 2 }, parts[0].range);
    try t.expectEqual(canon.Range{ .begin = 2, .end = 4 }, parts[1].range);
}
