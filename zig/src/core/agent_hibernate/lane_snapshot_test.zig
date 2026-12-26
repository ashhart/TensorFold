//! Host tests for lane `.tfsnap` export/import: part tables, exact round trips and fail-closed refusals.
const std = @import("std");
const format = @import("format.zig");
const cow = @import("cow_fork.zig");
const ls = @import("lane_snapshot.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

const tag_state = ls.tag("ssm_s");
const tag_conv = ls.tag("conv");
const tag_cursor = ls.tag("cursor");

/// A host lane with the parts a hybrid GPU lane keeps: BF16 KV rows, f32 SSM state, conv rows and a cursor.
const HostLane = struct {
    const layers = 2;
    const heads = 2;
    const dim = 8;
    const max_seq = 16;
    kv: [layers * 2 * max_seq * heads * dim * 2]u8 = @splat(0),
    ssm: [64]u8 = @splat(0),
    conv: [6]u8 = @splat(0),
    at: u32 = 0,
    tokens: [max_seq]u32 = @splat(0),
    rng_step: u64 = 0,
    model: [32]u8 = @splat(0x5a),
    contract: [32]u8 = @splat(0xc3),

    fn self(ctx: *anyopaque) *HostLane {
        return @ptrCast(@alignCast(ctx));
    }

    fn evict(ctx: *anyopaque, lane: u32, a: Allocator) anyerror!format.SessionState {
        const h = self(ctx);
        if (lane != 0) return error.UnknownLane;
        var cursor: [4]u8 = undefined;
        std.mem.writeInt(u32, &cursor, h.at, .little);
        const parts = [_]ls.Part{ .{ .tag = tag_state, .bytes = &h.ssm }, .{ .tag = tag_conv, .bytes = &h.conv }, .{ .tag = tag_cursor, .bytes = &cursor } };
        return .{
            .backend = .cuda_bf16,
            .kv_layout = .bf16,
            .model_digest = h.model,
            .contract_digest = h.contract,
            .layers = layers,
            .kv_heads = heads,
            .head_dim = dim,
            .seq_len = h.at,
            .prompt_len = h.at,
            .vocab_size = 0,
            .sampling = .{ .enabled = true, .seed = 99, .temperature = 0.7, .rng_step = h.rng_step },
            .tokens = try a.dupe(u32, h.tokens[0..h.at]),
            .recurrent_bytes = try ls.packParts(a, &parts),
            .kv_bytes = try a.dupe(u8, h.kv[0 .. layers * 2 * h.at * heads * dim * 2]),
        };
    }

    fn restore(ctx: *anyopaque, lane: u32, s: *const format.SessionState) anyerror!void {
        const h = self(ctx);
        if (lane != 0) return error.UnknownLane;
        const v = try ls.parseParts(s.recurrent_bytes);
        const ssm = try v.expect(tag_state, h.ssm.len);
        const conv = try v.expect(tag_conv, h.conv.len);
        const cursor = try v.expect(tag_cursor, 4);
        if (std.mem.readInt(u32, cursor[0..4], .little) != s.seq_len or s.tokens.len != s.seq_len) return error.LanePartShape;
        @memcpy(h.ssm[0..], ssm);
        @memcpy(h.conv[0..], conv);
        @memset(h.kv[0..], 0);
        @memcpy(h.kv[0..s.kv_bytes.len], s.kv_bytes);
        @memcpy(h.tokens[0..s.tokens.len], s.tokens);
        h.at = s.seq_len;
        h.rng_step = s.sampling.rng_step;
    }

    fn fork(_: *anyopaque, _: u32, _: u32) anyerror!void {
        return error.Unsupported;
    }

    fn digest(ctx: *anyopaque) [32]u8 {
        return self(ctx).contract;
    }

    fn vtable(h: *HostLane) cow.LaneHibernateVTable {
        return .{ .ctx = h, .backend_kind = .cuda_bf16, .kv_layout = .bf16, .evict_lane = evict, .restore_lane = restore, .fork_lane = fork, .contract_digest = digest };
    }

    fn shape() ls.Shape {
        return .{ .layers = layers, .kv_heads = heads, .head_dim = dim, .vocab_size = 0, .max_seq = max_seq };
    }

    fn fill(h: *HostLane, at: u32, salt: u8) void {
        for (h.kv[0 .. layers * 2 * at * heads * dim * 2], 0..) |*b, i| b.* = @truncate(i *% 31 +% salt);
        for (h.ssm[0..], 0..) |*b, i| b.* = @truncate(i *% 7 +% salt);
        h.conv = .{ 0x80, 0x00, 0x7f, 0xff, salt, 1 };
        for (h.tokens[0..at], 0..) |*tok, i| tok.* = @intCast(1000 + i * 3 + salt);
        h.at = at;
        h.rng_step = 17 + @as(u64, salt);
    }

    fn expectSame(want: *const HostLane, got: *const HostLane) !void {
        try t.expectEqualSlices(u8, &want.kv, &got.kv);
        try t.expectEqualSlices(u8, &want.ssm, &got.ssm);
        try t.expectEqualSlices(u8, &want.conv, &got.conv);
        try t.expectEqualSlices(u32, &want.tokens, &got.tokens);
        try t.expectEqual(want.at, got.at);
        try t.expectEqual(want.rng_step, got.rng_step);
    }
};

test "lane_snapshot: part tables pack canonically and refuse every malformed shape" {
    const a = t.allocator;
    const parts = [_]ls.Part{ .{ .tag = ls.tag("a"), .bytes = "xyz" }, .{ .tag = ls.tag("bb"), .bytes = "" }, .{ .tag = ls.tag("c"), .bytes = "12345" } };
    const blob = try ls.packParts(a, &parts);
    defer a.free(blob);
    try t.expectEqual(@as(usize, 0), blob.len % 4);
    const v = try ls.parseParts(blob);
    try t.expectEqualStrings("xyz", v.get(ls.tag("a")).?);
    try t.expectEqualStrings("", try v.expect(ls.tag("bb"), 0));
    try t.expectEqualStrings("12345", try v.expect(ls.tag("c"), 5));
    try t.expectError(error.LanePartShape, v.expect(ls.tag("c"), 4));
    try t.expectError(error.LanePartMissing, v.expect(ls.tag("zz"), 0));

    const dup = [_]ls.Part{ .{ .tag = ls.tag("a"), .bytes = "1" }, .{ .tag = ls.tag("a"), .bytes = "2" } };
    try t.expectError(error.LanePartsCorrupt, ls.packParts(a, &dup));

    const bad = try a.dupe(u8, blob);
    defer a.free(bad);
    const Case = struct { at: usize, xor: u8 };
    const pad_at = 16 + 3 * 16 + 3;
    const len_at = 16 + 2 * 16 + 8 + 7;
    for ([_]Case{ .{ .at = 0, .xor = 1 }, .{ .at = 4, .xor = 1 }, .{ .at = 8, .xor = 0x40 }, .{ .at = 12, .xor = 1 }, .{ .at = pad_at, .xor = 1 }, .{ .at = len_at, .xor = 0x80 } }) |c| {
        @memcpy(bad, blob);
        bad[c.at] ^= c.xor;
        try t.expectError(error.LanePartsCorrupt, ls.parseParts(bad));
    }
    try t.expectError(error.LanePartsCorrupt, ls.parseParts(blob[0 .. blob.len - 4]));
    const longer = try a.alloc(u8, blob.len + 4);
    defer a.free(longer);
    @memset(longer, 0);
    @memcpy(longer[0..blob.len], blob);
    try t.expectError(error.LanePartsCorrupt, ls.parseParts(longer));
}

test "lane_snapshot: export -> clear lane -> import restores KV, recurrent parts, RNG and cursor bit-identically" {
    const a = t.allocator;
    var lane: HostLane = .{};
    lane.fill(11, 3);
    const before = lane;
    var frozen = try ls.exportLaneSnapshot(lane.vtable(), a, 0);
    defer frozen.deinit();
    try t.expect(frozen.kv_pages > 0 and frozen.recurrent_pages > 0);

    lane = .{};
    var thawed = try ls.importLaneSnapshot(lane.vtable(), a, 0, frozen.bytes, HostLane.shape(), before.model);
    defer thawed.deinit();
    try HostLane.expectSame(&before, &lane);
    try t.expectEqual(frozen.state_sha256, thawed.header.state_sha256);
    try t.expectEqual(@as(u64, 99), thawed.header.sampling.seed);

    var again = try ls.exportLaneSnapshot(lane.vtable(), a, 0);
    defer again.deinit();
    try t.expectEqualSlices(u8, frozen.bytes, again.bytes);
}

test "lane_snapshot: import refuses backend, layout, shape, model, contract and byte tampering before restore" {
    const a = t.allocator;
    var src: HostLane = .{};
    src.fill(9, 5);
    var frozen = try ls.exportLaneSnapshot(src.vtable(), a, 0);
    defer frozen.deinit();

    var dst: HostLane = .{};
    dst.fill(4, 77);
    const untouched = dst;
    const shape = HostLane.shape();
    var vt = dst.vtable();
    vt.backend_kind = .metal_bf16;
    try t.expectError(error.LaneBackendMismatch, ls.importLaneSnapshot(vt, a, 0, frozen.bytes, shape, src.model));
    vt = dst.vtable();
    vt.kv_layout = .fp16;
    try t.expectError(error.LaneLayoutMismatch, ls.importLaneSnapshot(vt, a, 0, frozen.bytes, shape, src.model));
    var narrow = shape;
    narrow.head_dim = 16;
    try t.expectError(error.LaneShapeMismatch, ls.importLaneSnapshot(dst.vtable(), a, 0, frozen.bytes, narrow, src.model));
    narrow = shape;
    narrow.max_seq = 8;
    try t.expectError(error.LaneShapeMismatch, ls.importLaneSnapshot(dst.vtable(), a, 0, frozen.bytes, narrow, src.model));
    var other_model = src.model;
    other_model[3] ^= 1;
    try t.expectError(error.ModelDigestMismatch, ls.importLaneSnapshot(dst.vtable(), a, 0, frozen.bytes, shape, other_model));
    dst.contract[0] ^= 1;
    try t.expectError(error.ContractDigestMismatch, ls.importLaneSnapshot(dst.vtable(), a, 0, frozen.bytes, shape, src.model));
    dst.contract[0] ^= 1;
    const bad = try a.dupe(u8, frozen.bytes);
    defer a.free(bad);
    bad[format.header_bytes + 7] ^= 0x10;
    try t.expectError(error.SnapshotChecksumMismatch, ls.importLaneSnapshot(dst.vtable(), a, 0, bad, shape, src.model));
    try HostLane.expectSame(&untouched, &dst);
}

test "lane_snapshot: export refuses a state whose contract, backend or layout is not the lane's" {
    const a = t.allocator;
    var lane: HostLane = .{};
    lane.fill(5, 1);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const s = try HostLane.evict(&lane, 0, arena.allocator());
    var other = lane.contract;
    other[31] ^= 0xff;
    try t.expectError(error.ContractDigestMismatch, ls.exportState(a, s, .cuda_bf16, .bf16, other));
    try t.expectError(error.LaneBackendMismatch, ls.exportState(a, s, .metal_bf16, .bf16, lane.contract));
    try t.expectError(error.LaneLayoutMismatch, ls.exportState(a, s, .cuda_bf16, .fp16, lane.contract));
    var torn = s;
    torn.recurrent_bytes = s.recurrent_bytes[0 .. s.recurrent_bytes.len - 4];
    try t.expectError(error.LanePartsCorrupt, ls.exportState(a, torn, .cuda_bf16, .bf16, lane.contract));
}
