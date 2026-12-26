//! Host unit and fail-closed negative tests for SiOQ-DynaMoE Soft-LRU and SIQPROF2 primitives.

const std = @import("std");
const lru = @import("sioq_dynamoe_lru.zig");
const proto = @import("sioq_dynamoe_proto.zig");
const sioq = @import("sioq_v098_types");

const test_slab_bytes: u64 = 6_275_072;

fn resealProtoBlob(blob: []u8) void {
    var hdr: proto.ProtoFileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(proto.ProtoFileHeader)]);
    hdr.crc32c = sioq.crc32c(blob[@sizeOf(proto.ProtoFileHeader)..], 0);
    @memcpy(blob[0..@sizeOf(proto.ProtoFileHeader)], std.mem.asBytes(&hdr));
}

test "sioq_dynamoe: PrefixExpertEntry bit-exact 4-byte layout" {
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(proto.PrefixExpertEntry));
    const e: proto.PrefixExpertEntry = .{ .layer = 93, .expert = 383, .was_hot = 1, .mass_q9 = 511 };
    const bits: u32 = @bitCast(e);
    const rt: proto.PrefixExpertEntry = @bitCast(bits);
    try std.testing.expectEqual(e, rt);
}

test "sioq_dynamoe: monotonicNs uses checked cross-platform shim" {
    const t0 = try lru.monotonicNs();
    const t1 = try lru.monotonicNs();
    try std.testing.expect(t1 >= t0);
}

test "sioq_dynamoe: Soft-LRU defaults to step-only determinism and supports opt-in dual-clock" {
    const def_cfg: lru.SoftLruConfig = .{};
    try std.testing.expect(def_cfg.step_clock_only);
    try std.testing.expectEqual(lru.staleMult(128, 0, def_cfg), lru.staleMult(128, 999_000_000_000, def_cfg));
    try std.testing.expect(!lru.isStale(100, 999_000_000_000, def_cfg));
    try std.testing.expect(lru.isStale(512, 0, def_cfg));

    const dual = lru.SoftLruConfig.dualClock();
    try std.testing.expect(!dual.step_clock_only);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), lru.staleMult(0, 0, dual), 1e-6);
    try std.testing.expect(lru.staleMult(256, 0, dual) < 0.38 and lru.staleMult(256, 0, dual) > 0.35);
    try std.testing.expect(lru.staleMult(0, 180_000_000_000, dual) < 0.38 and lru.staleMult(0, 180_000_000_000, dual) > 0.35);
    try std.testing.expect(!lru.isStale(100, 100_000_000_000, dual));
    try std.testing.expect(lru.isStale(512, 0, dual));
    try std.testing.expect(lru.isStale(0, 300_000_000_000, dual));
}

test "sioq_dynamoe: HotPoolState honors pinning, leases, finiteness, and NaN victim ordering" {
    const gpa = std.testing.allocator;
    const cfg: lru.SoftLruConfig = .{ .tau_steps = 100.0, .stale_steps = 200 };
    var pool = try lru.HotPoolState.init(gpa, 3, cfg);
    defer pool.deinit();

    try std.testing.expectEqual(@as(?usize, 0), pool.pickVictim(0, 0));
    try std.testing.expect(!pool.place(0, 0, 1, std.math.nan(f32), false, 0, 0));
    try std.testing.expect(!pool.place(0, 0, 1, std.math.inf(f32), false, 0, 0));
    try std.testing.expect(pool.place(0, 0, 1, 10.0, true, 10, 0));
    try std.testing.expect(pool.place(1, 0, 2, 1.0, false, 100, 0));
    try std.testing.expect(pool.place(2, 0, 3, 5.0, false, 10, 0));
    try std.testing.expect(!pool.touch(1, std.math.nan(f32), 105, 0));

    // Slot 0 is pinned and slot 2 is stale (idle 240 >= 200), so slot 2 is evicted first.
    try std.testing.expect(!pool.place(0, 1, 9, 99.0, false, 250, 0));
    try std.testing.expectEqual(@as(?usize, 2), pool.pickVictim(250, 0));

    // Leasing slot 2 protects it so slot 1 becomes the only victim.
    try std.testing.expect(pool.acquireLease(2));
    try std.testing.expect(!pool.isEvictable(2));
    try std.testing.expectEqual(@as(?usize, 1), pool.pickVictim(250, 0));

    // Leasing slot 1 too leaves no evictable slot.
    try std.testing.expect(pool.acquireLease(1));
    try std.testing.expectEqual(@as(?usize, null), pool.pickVictim(250, 0));

    try std.testing.expect(pool.releaseLease(2));
    try std.testing.expect(!pool.releaseLease(0));
    try std.testing.expectEqual(@as(?usize, 2), pool.pickVictim(250, 0));

    // A corrupted NaN score must always be evicted before any finite slot in deterministic order.
    pool.slots[1].score = std.math.nan(f32);
    pool.slots[1].last_step = 249;
    try std.testing.expect(pool.releaseLease(1));
    try std.testing.expectEqual(@as(?usize, 2), pool.pickVictim(250, 0));
    pool.slots[2].last_step = 249;
    try std.testing.expectEqual(@as(?usize, 1), pool.pickVictim(250, 0));
}

test "sioq_dynamoe: hot-slot lookup and cold fallback yield byte-identical payloads" {
    const gpa = std.testing.allocator;
    const expert_bytes: usize = 256;
    const n_experts: usize = 4;
    var cold_store: [n_experts * expert_bytes]u8 = undefined;
    for (0..n_experts) |e| {
        for (0..expert_bytes) |b| {
            cold_store[e * expert_bytes + b] = @truncate((e * 37 +% b * 13 +% 7) & 0xFF);
        }
    }

    var hot_buf: [2 * expert_bytes]u8 = @splat(0);
    var pool = try lru.HotPoolState.init(gpa, 2, .{ .stale_steps = 10 });
    defer pool.deinit();

    // Load experts 1 and 3 into hot slots 0 and 1.
    try std.testing.expect(pool.place(0, 2, 1, 5.0, false, 1, 0));
    @memcpy(hot_buf[0..expert_bytes], cold_store[1 * expert_bytes .. 2 * expert_bytes]);
    try std.testing.expect(pool.place(1, 2, 3, 2.0, false, 1, 0));
    @memcpy(hot_buf[expert_bytes .. 2 * expert_bytes], cold_store[3 * expert_bytes .. 4 * expert_bytes]);

    // Hot hit and cold fallback must return byte-identical payloads for every expert.
    for (0..n_experts) |e| {
        const expected = cold_store[e * expert_bytes .. (e + 1) * expert_bytes];
        const actual = if (pool.findSlot(2, @intCast(e))) |slot|
            hot_buf[slot * expert_bytes .. (slot + 1) * expert_bytes]
        else
            cold_store[e * expert_bytes .. (e + 1) * expert_bytes];
        try std.testing.expectEqualSlices(u8, expected, actual);
    }

    // Evicting expert 3 for expert 0 preserves byte-exact parity across both hot and cold paths.
    const victim = pool.pickVictim(20, 0).?;
    try std.testing.expectEqual(@as(usize, 1), victim);
    try std.testing.expect(pool.place(victim, 2, 0, 9.0, false, 20, 0));
    @memcpy(hot_buf[victim * expert_bytes .. (victim + 1) * expert_bytes], cold_store[0..expert_bytes]);
    for (0..n_experts) |e| {
        const expected = cold_store[e * expert_bytes .. (e + 1) * expert_bytes];
        const actual = if (pool.findSlot(2, @intCast(e))) |slot|
            hot_buf[slot * expert_bytes .. (slot + 1) * expert_bytes]
        else
            cold_store[e * expert_bytes .. (e + 1) * expert_bytes];
        try std.testing.expectEqualSlices(u8, expected, actual);
    }
}

test "sioq_dynamoe: selectGlobalPrewarm honors floor, pin ratio, and rejects bad inputs" {
    const gpa = std.testing.allocator;
    const n_layers: u32 = 40;
    const ep_len: u32 = 16;
    const active_slots: u32 = 438;
    var layer_psi: [n_layers]f32 = undefined;
    var sens: [n_layers * ep_len]f32 = undefined;
    for (0..n_layers) |li| {
        layer_psi[li] = if (li < 4) 4.0 else 1.0;
        for (0..ep_len) |e| {
            sens[li * ep_len + e] = 1.0 + @as(f32, @floatFromInt(e)) * 0.1;
        }
    }
    const picks = try lru.selectGlobalPrewarm(gpa, n_layers, ep_len, active_slots, 4, &layer_psi, &sens, 70);
    defer gpa.free(picks);
    try std.testing.expectEqual(@as(usize, active_slots), picks.len);
    var per_layer: [n_layers]u32 = @splat(0);
    var pinned_cnt: usize = 0;
    for (picks) |p| {
        per_layer[p.layer] += 1;
        if (p.pinned) pinned_cnt += 1;
    }
    for (0..n_layers) |li| try std.testing.expect(per_layer[li] >= 4);
    for (0..4) |li| try std.testing.expectEqual(@as(u32, ep_len), per_layer[li]);
    try std.testing.expectEqual(@as(usize, (active_slots * 70) / 100), pinned_cnt);

    // Short layer_psi, non-finite inputs, and u16 overflow must return named errors.
    try std.testing.expectError(error.InvalidArg, lru.selectGlobalPrewarm(gpa, n_layers, ep_len, 4, 1, layer_psi[0..2], &sens, 50));
    try std.testing.expectError(error.InvalidArg, lru.selectGlobalPrewarm(gpa, 0, ep_len, 4, 1, &layer_psi, &sens, 50));
    try std.testing.expectError(error.Overflow, lru.selectGlobalPrewarm(gpa, 70_000, 1, 1, 0, &layer_psi, &sens, 0));

    layer_psi[0] = std.math.nan(f32);
    try std.testing.expectError(error.NonFiniteValue, lru.selectGlobalPrewarm(gpa, n_layers, ep_len, 4, 1, &layer_psi, &sens, 50));
    layer_psi[0] = 4.0;
    sens[5] = std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteValue, lru.selectGlobalPrewarm(gpa, n_layers, ep_len, 4, 1, &layer_psi, &sens, 50));
}

test "sioq_dynamoe: computeSlabLayout derives geometry from caller slab_bytes and guards bounds" {
    try std.testing.expectError(error.InvalidArg, lru.computeSlabLayout(0, 64, 1024, 4, 1, .hybrid21, false, 8));
    try std.testing.expectError(error.InvalidArg, lru.computeSlabLayout(test_slab_bytes, 0, 1024, 4, 1, .hybrid21, false, 8));
    try std.testing.expectError(error.InvalidArg, lru.computeSlabLayout(test_slab_bytes, 64, 1024, 0, 1, .triple, false, 8));
    try std.testing.expectError(error.Overflow, lru.computeSlabLayout(std.math.maxInt(u64), 1, 16, 4, 1, .triple, false, 0));

    const h21 = try lru.computeSlabLayout(test_slab_bytes, 64, 15360, 40, 8, .hybrid21, false, 32);
    try std.testing.expect(h21.pool_bytes <= 64 * (1024 * 1024 * 1024));
    try std.testing.expect(h21.triple_active >= 1800 and h21.down_active >= 5400);
    try std.testing.expectEqual(h21.triple_active + h21.down_active, h21.active_slots);
    try std.testing.expectEqual(@as(u64, 0), (try h21.slotByteOffset(h21.triple_active)) % 16384);
    try std.testing.expectError(error.InvalidSlot, h21.slotByteOffset(h21.total_slots));

    const alt = try lru.computeSlabLayout(4 * 1024 * 1024, 1, 1024, 4, 1, .down, false, 0);
    try std.testing.expectEqual(@as(u32, 256), alt.down_active);
    try std.testing.expectEqual(@as(u64, 4 * 1024 * 1024), try alt.slotByteOffset(1));

    const down = try lru.computeSlabLayout(test_slab_bytes, 16, 7680, 40, 4, .down, true, 64);
    try std.testing.expect(down.pool_bytes <= 16 * (1024 * 1024 * 1024));
    try std.testing.expectEqual(@as(u32, 0), down.triple_active);
    try std.testing.expect(down.down_active >= 2600);
    try std.testing.expectEqual(lru.SlotKind.down, down.staging_kind);
    try std.testing.expectEqual(lru.SlotKind.down, down.slotKind(0));
    try std.testing.expectEqual(lru.SlotKind.triple, h21.slotKind(0));
}

test "sioq_dynamoe: ProtoBank.init bounds and updateFromScores fail-closed validation" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.InvalidDimensions, proto.ProtoBank.init(gpa, 0, 16, 4));
    try std.testing.expectError(error.InvalidDimensions, proto.ProtoBank.init(gpa, proto.MAX_PROTO_LAYERS + 1, 16, 4));
    try std.testing.expectError(error.InvalidDimensions, proto.ProtoBank.init(gpa, 4, proto.MAX_PROTO_EXPERTS + 1, 4));
    try std.testing.expectError(error.InvalidProtoK, proto.ProtoBank.init(gpa, 4, 16, 0));
    try std.testing.expectError(error.InvalidProtoK, proto.ProtoBank.init(gpa, 4, 16, proto.MAX_PROTO_K + 1));

    var bank = try proto.ProtoBank.init(gpa, 4, 16, 4);
    defer bank.deinit();
    const sk = proto.computeTokenSketch(&[_]u32{ 1, 2, 3, 4 });
    var sc: [64]f32 = @splat(0.1);
    const gl: [64]f32 = @splat(0.05);

    try std.testing.expectError(error.InvalidArg, bank.updateFromScores(&sk, sc[0..10], &gl, null, 1));
    try std.testing.expectError(error.InvalidArg, bank.updateFromScores(&sk, &sc, gl[0..10], null, 1));
    try std.testing.expectError(error.InvalidArg, bank.updateFromScores(&sk, &sc, &gl, gl[0..4], 1));

    sc[0] = std.math.nan(f32);
    try std.testing.expectError(error.NonFiniteValue, bank.updateFromScores(&sk, &sc, &gl, null, 1));
    try std.testing.expectEqual(@as(usize, 0), bank.used_k);

    sc[0] = 0.2;
    var bad_sk = sk;
    bad_sk[3] = std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteValue, bank.updateFromScores(&bad_sk, &sc, &gl, null, 1));
    try std.testing.expectEqual(@as(usize, 0), bank.used_k);
}

test "sioq_dynamoe: SIQPROF2 deserialize fails closed without mutating existing bank" {
    const gpa = std.testing.allocator;
    var bank = try proto.ProtoBank.init(gpa, 4, 16, 4);
    defer bank.deinit();

    const code_toks = [_]u32{ 101, 202, 303, 404, 505, 606, 707, 808, 101, 202, 303, 404 };
    const prose_toks = [_]u32{ 9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010 };
    const sk_code = proto.computeTokenSketch(&code_toks);
    const sk_prose = proto.computeTokenSketch(&prose_toks);
    try std.testing.expect(proto.cosineSim(&sk_code, &sk_code) > 0.99);
    try std.testing.expect(proto.cosineSim(&sk_code, &sk_prose) < 0.70);

    var sc_code: [64]f32 = @splat(0.0);
    sc_code[0 * 16 + 3] = 0.8;
    sc_code[1 * 16 + 7] = 0.6;
    var sc_prose: [64]f32 = @splat(0.0);
    sc_prose[2 * 16 + 11] = 0.9;
    const global: [64]f32 = @splat(0.05);

    const p0 = try bank.updateFromScores(&sk_code, &sc_code, &global, null, 1000);
    const p1 = try bank.updateFromScores(&sk_prose, &sc_prose, &global, null, 2000);
    try std.testing.expect(p0 != p1);
    try std.testing.expectEqual(@as(usize, 2), bank.used_k);

    const m = bank.match(&sk_code).?;
    try std.testing.expectEqual(p0, m.idx);
    try std.testing.expect(m.switched);
    try std.testing.expectEqual(@as(u16, 0), bank.slots[p0].top_experts[0].layer);
    try std.testing.expectEqual(@as(u16, 3), bank.slots[p0].top_experts[0].expert);

    const blob = try bank.serialize(gpa);
    defer gpa.free(blob);
    var dst = try proto.ProtoBank.init(gpa, 4, 16, 4);
    defer dst.deinit();
    var sentinel_sc: [64]f32 = @splat(0.0);
    sentinel_sc[3 * 16 + 15] = 0.75;
    _ = try dst.updateFromScores(&sk_code, &sentinel_sc, &global, null, 42);
    const saved_slots = try gpa.dupe(proto.ProtoSlot, dst.slots);
    defer gpa.free(saved_slots);
    const saved_used = dst.used_k;

    const slot1_off = @sizeOf(proto.ProtoFileHeader) + @sizeOf(proto.ProtoSlot);

    // Slot 0 valid, slot 1 top_len > 256 (with valid CRC) must leave dst completely unchanged.
    const bad_len = try gpa.dupe(u8, blob);
    defer gpa.free(bad_len);
    var s1: proto.ProtoSlot = undefined;
    @memcpy(std.mem.asBytes(&s1), bad_len[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)]);
    s1.top_len = proto.PROTO_TOP_M + 1;
    @memcpy(bad_len[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)], std.mem.asBytes(&s1));
    resealProtoBlob(bad_len);
    try std.testing.expect(!dst.deserialize(bad_len));
    try std.testing.expectEqual(saved_used, dst.used_k);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(saved_slots), std.mem.sliceAsBytes(dst.slots));

    // Slot 0 valid, slot 1 OOB layer/expert (with valid CRC) must leave dst completely unchanged.
    const bad_layer = try gpa.dupe(u8, blob);
    defer gpa.free(bad_layer);
    @memcpy(std.mem.asBytes(&s1), bad_layer[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)]);
    s1.top_experts[0].layer = 4;
    @memcpy(bad_layer[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)], std.mem.asBytes(&s1));
    resealProtoBlob(bad_layer);
    try std.testing.expect(!dst.deserialize(bad_layer));
    try std.testing.expectEqual(saved_used, dst.used_k);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(saved_slots), std.mem.sliceAsBytes(dst.slots));

    const bad_expert = try gpa.dupe(u8, blob);
    defer gpa.free(bad_expert);
    @memcpy(std.mem.asBytes(&s1), bad_expert[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)]);
    s1.top_experts[0].expert = 16;
    @memcpy(bad_expert[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)], std.mem.asBytes(&s1));
    resealProtoBlob(bad_expert);
    try std.testing.expect(!dst.deserialize(bad_expert));
    try std.testing.expectEqual(saved_used, dst.used_k);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(saved_slots), std.mem.sliceAsBytes(dst.slots));

    // Slot 0 valid, slot 1 NaN/Inf centroid (with valid CRC) must leave dst completely unchanged.
    const bad_nan = try gpa.dupe(u8, blob);
    defer gpa.free(bad_nan);
    @memcpy(std.mem.asBytes(&s1), bad_nan[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)]);
    s1.centroid[0] = std.math.nan(f32);
    @memcpy(bad_nan[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)], std.mem.asBytes(&s1));
    resealProtoBlob(bad_nan);
    try std.testing.expect(!dst.deserialize(bad_nan));
    try std.testing.expectEqual(saved_used, dst.used_k);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(saved_slots), std.mem.sliceAsBytes(dst.slots));

    const bad_inf = try gpa.dupe(u8, blob);
    defer gpa.free(bad_inf);
    @memcpy(std.mem.asBytes(&s1), bad_inf[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)]);
    s1.centroid[7] = std.math.inf(f32);
    @memcpy(bad_inf[slot1_off .. slot1_off + @sizeOf(proto.ProtoSlot)], std.mem.asBytes(&s1));
    resealProtoBlob(bad_inf);
    try std.testing.expect(!dst.deserialize(bad_inf));
    try std.testing.expectEqual(saved_used, dst.used_k);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(saved_slots), std.mem.sliceAsBytes(dst.slots));

    // Reject uk > max_k with no silent truncation and leave dst completely unchanged.
    var small = try proto.ProtoBank.init(gpa, 4, 16, 1);
    defer small.deinit();
    var small_sc: [64]f32 = @splat(0.0);
    small_sc[1] = 0.5;
    _ = try small.updateFromScores(&sk_code, &small_sc, &global, null, 7);
    const saved_small = try gpa.dupe(proto.ProtoSlot, small.slots);
    defer gpa.free(saved_small);
    try std.testing.expect(!small.deserialize(blob));
    try std.testing.expectEqual(@as(usize, 1), small.used_k);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(saved_small), std.mem.sliceAsBytes(small.slots));

    // Valid roundtrip commits cleanly.
    try std.testing.expect(dst.deserialize(blob));
    try std.testing.expectEqual(@as(usize, 2), dst.used_k);

    // Payload corruption, bad magic, truncation, trailing bytes, and wrong dims must fail closed.
    blob[blob.len - 1] ^= 0x5A;
    try std.testing.expect(!dst.deserialize(blob));
    blob[blob.len - 1] ^= 0x5A;
    blob[0] = 'X';
    try std.testing.expect(!dst.deserialize(blob));
    blob[0] = 'S';
    try std.testing.expect(!dst.deserialize(blob[0 .. blob.len - 1]));

    const with_tail = try gpa.alloc(u8, blob.len + 1);
    defer gpa.free(with_tail);
    @memcpy(with_tail[0..blob.len], blob);
    with_tail[blob.len] = 0;
    try std.testing.expect(!dst.deserialize(with_tail));

    var wrong_dims = try proto.ProtoBank.init(gpa, 2, 16, 4);
    defer wrong_dims.deinit();
    try std.testing.expect(!wrong_dims.deserialize(blob));
}

test "sioq_dynamoe: decodeSketchHeader, parseDomainIdHeader, and buildPrefixManifestFromHist" {
    const gpa = std.testing.allocator;
    const orig = proto.computeTextSketch("fn main() { const x = 42; return x + 1; }");
    var qbytes: [proto.SKETCH_DIM]u8 = undefined;
    for (0..proto.SKETCH_DIM) |i| {
        const clamped = std.math.clamp(@round(orig[i] * 127.0), -127.0, 127.0);
        const qi: i8 = @intFromFloat(clamped);
        qbytes[i] = @bitCast(qi);
    }
    var b64_buf: [128]u8 = undefined;
    const encoded = std.base64.standard.Encoder.encode(&b64_buf, &qbytes);
    const decoded = proto.decodeSketchHeader(encoded) orelse return error.TestUnexpectedResult;
    try std.testing.expect(proto.cosineSim(&orig, &decoded) > 0.995);
    try std.testing.expect(proto.decodeSketchHeader("") == null);
    try std.testing.expect(proto.decodeSketchHeader("not-valid-base64!!!") == null);
    const zeros: [proto.SKETCH_DIM]u8 = @splat(0);
    const z_enc = std.base64.standard.Encoder.encode(&b64_buf, &zeros);
    try std.testing.expect(proto.decodeSketchHeader(z_enc) == null);

    try std.testing.expectEqual(@as(u32, 0xdeadbeef), try proto.parseDomainIdHeader("deadbeef"));
    try std.testing.expectError(error.InvalidDomainId, proto.parseDomainIdHeader(""));
    try std.testing.expectError(error.InvalidDomainId, proto.parseDomainIdHeader("zzzz"));
    try std.testing.expectError(error.InvalidDomainId, proto.parseDomainIdHeader("123456789"));

    const hist = [_]u32{ 5, 0, 100, 20, 0, 50 };
    const slot_map = [_]i32{ -1, -1, 0, -1, -1, 1 };
    const manifest = try proto.buildPrefixManifestFromHist(gpa, 2, 3, &hist, &slot_map, 2);
    defer gpa.free(manifest);
    try std.testing.expectEqual(@as(usize, 2), manifest.len);
    try std.testing.expectEqual(@as(u10, 0), manifest[0].layer);
    try std.testing.expectEqual(@as(u12, 2), manifest[0].expert);
    try std.testing.expectEqual(@as(u1, 1), manifest[0].was_hot);
    try std.testing.expectEqual(@as(u9, 511), manifest[0].mass_q9);
    try std.testing.expectEqual(@as(u10, 1), manifest[1].layer);
    try std.testing.expectEqual(@as(u12, 2), manifest[1].expert);
    try std.testing.expectEqual(@as(u1, 1), manifest[1].was_hot);

    try std.testing.expectError(error.InvalidArg, proto.buildPrefixManifestFromHist(gpa, 0, 3, &hist, &slot_map, 2));
    try std.testing.expectError(error.InvalidArg, proto.buildPrefixManifestFromHist(gpa, 2, 3, hist[0..2], &slot_map, 2));
    try std.testing.expectError(error.InvalidArg, proto.buildPrefixManifestFromHist(gpa, 2, 3, &hist, slot_map[0..2], 2));
    try std.testing.expectError(error.Overflow, proto.buildPrefixManifestFromHist(gpa, 1025, 1, &hist, &slot_map, 2));
}

test "sioq_dynamoe: failing_allocator handles init OOM cleanly" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, proto.ProtoBank.init(failing.allocator(), 4, 16, 4));
    try std.testing.expectError(error.OutOfMemory, lru.HotPoolState.init(failing.allocator(), 8, .{}));
}

test "sioq_dynamoe: hybrid21 computeSlabLayout avoids u64 overflow when budget <= reserve" {
    const gib: u64 = 1024 * 1024 * 1024;
    const layout = try lru.computeSlabLayout(4 * gib, 10_000_000_000, 20, 1, 1, .hybrid21, true, 2_600_000_000);
    try std.testing.expectEqual(@as(u32, 0), layout.staging);
    try std.testing.expectEqual(@as(u32, 20), layout.active_slots);
}
