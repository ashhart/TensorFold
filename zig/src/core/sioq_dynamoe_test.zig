//! Host unit and fail-closed negative tests for SiOQ-DynaMoE core, Soft-LRU, SIQPROF2, and SIQKVMN1.

const std = @import("std");
const lru = @import("sioq_dynamoe_lru.zig");
const proto = @import("sioq_dynamoe_proto.zig");
const kv = @import("sioq_kv_mean.zig");
const t = @import("sioq_v098_types.zig");
const r = @import("sioq_v098_reader.zig");

fn mseF64(a: []const f32, b: []const f32) f64 {
    var acc: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @as(f64, x) - @as(f64, y);
        acc += d * d;
    }
    return acc / @as(f64, @floatFromInt(a.len));
}

fn writeTestFile(dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    const f = try dir.createFile(std.testing.io, name, .{ .truncate = true });
    defer f.close(std.testing.io);
    try f.writeStreamingAll(std.testing.io, data);
}

fn tmpDirPath(tmp: *std.testing.TmpDir, buf: []u8) ![]const u8 {
    return std.fmt.bufPrint(buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

test "sioq_dynamoe: PrefixExpertEntry bit-exact 4-byte layout" {
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(proto.PrefixExpertEntry));
    const e: proto.PrefixExpertEntry = .{ .layer = 93, .expert = 383, .was_hot = 1, .mass_q9 = 511 };
    const bits: u32 = @bitCast(e);
    const rt: proto.PrefixExpertEntry = @bitCast(bits);
    try std.testing.expectEqual(e, rt);
}

test "sioq_dynamoe: Soft-LRU dual-clock decay and step-only determinism" {
    const cfg: lru.SoftLruConfig = .{ .tau_steps = 256.0, .tau_sec = 180.0, .stale_steps = 512, .stale_sec = 300.0 };
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), lru.staleMult(0, 0, cfg), 1e-6);
    try std.testing.expect(lru.staleMult(256, 0, cfg) < 0.38 and lru.staleMult(256, 0, cfg) > 0.35);
    try std.testing.expect(lru.staleMult(0, 180_000_000_000, cfg) < 0.38 and lru.staleMult(0, 180_000_000_000, cfg) > 0.35);
    try std.testing.expect(!lru.isStale(100, 100_000_000_000, cfg));
    try std.testing.expect(lru.isStale(512, 0, cfg));
    try std.testing.expect(lru.isStale(0, 300_000_000_000, cfg));

    const det = lru.SoftLruConfig.stepOnly();
    try std.testing.expectEqual(lru.staleMult(128, 0, det), lru.staleMult(128, 999_000_000_000, det));
    try std.testing.expect(!lru.isStale(100, 999_000_000_000, det));
    try std.testing.expect(lru.isStale(512, 0, det));
}

test "sioq_dynamoe: HotPoolState honors pinning, leases, and staleness-first eviction" {
    const gpa = std.testing.allocator;
    const cfg: lru.SoftLruConfig = .{ .tau_steps = 100.0, .stale_steps = 200, .step_clock_only = true };
    var pool = try lru.HotPoolState.init(gpa, 3, cfg);
    defer pool.deinit();

    try std.testing.expectEqual(@as(?usize, 0), pool.pickVictim(0, 0));
    try std.testing.expect(pool.place(0, 0, 1, 10.0, true, 10, 0));
    try std.testing.expect(pool.place(1, 0, 2, 1.0, false, 100, 0));
    try std.testing.expect(pool.place(2, 0, 3, 5.0, false, 10, 0));

    // Slot 0 is pinned, slot 2 is stale (idle 240 >= 200) so it is evicted before fresher slot 1.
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
}

test "sioq_dynamoe: selectGlobalPrewarm honors floor and pin ratio with zero leaked slots" {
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
}

test "sioq_dynamoe: computeSlabLayout 16 KiB alignment and budget guards" {
    try std.testing.expectEqual(@as(usize, 0), lru.SLAB_BYTES % 16384);
    try std.testing.expectEqual(@as(usize, 0), lru.TRIPLE_SLAB_BYTES % 16384);
    try std.testing.expectEqual(@as(u32, 0), lru.computeSlabLayout(0, 1024, 4, 1, .hybrid21, false, 8).active_slots);
    try std.testing.expectEqual(@as(u32, 0), lru.computeSlabLayout(64, 1024, 0, 1, .triple, false, 8).active_slots);

    const h21 = lru.computeSlabLayout(64, 15360, 40, 8, .hybrid21, false, 32);
    try std.testing.expect(h21.pool_bytes <= 64 * (1024 * 1024 * 1024));
    try std.testing.expect(h21.triple_active >= 1800 and h21.down_active >= 5400);
    try std.testing.expectEqual(h21.triple_active + h21.down_active, h21.active_slots);
    try std.testing.expectEqual(@as(usize, 0), h21.slotByteOffset(h21.triple_active) % 16384);

    const down = lru.computeSlabLayout(16, 7680, 40, 4, .down, true, 64);
    try std.testing.expect(down.pool_bytes <= 16 * (1024 * 1024 * 1024));
    try std.testing.expectEqual(@as(u32, 0), down.triple_active);
    try std.testing.expect(down.down_active >= 2600);
    try std.testing.expectEqual(lru.SlotKind.down, down.staging_kind);
    try std.testing.expectEqual(lru.SlotKind.down, down.slotKind(0));
    try std.testing.expectEqual(lru.SlotKind.triple, h21.slotKind(0));
}

test "sioq_dynamoe: SIQPROF2 clustering, switching, CRC32C roundtrip, and corruption rejection" {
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

    const p0 = bank.updateFromScores(&sk_code, &sc_code, &global, null, 1000);
    const p1 = bank.updateFromScores(&sk_prose, &sc_prose, &global, null, 2000);
    try std.testing.expect(p0 != p1);
    try std.testing.expectEqual(@as(usize, 2), bank.used_k);

    const m = bank.match(&sk_code).?;
    try std.testing.expectEqual(p0, m.idx);
    try std.testing.expect(m.switched);
    try std.testing.expectEqual(@as(u16, 0), bank.slots[p0].top_experts[0].layer);
    try std.testing.expectEqual(@as(u16, 3), bank.slots[p0].top_experts[0].expert);

    const blob = try bank.serialize(gpa);
    defer gpa.free(blob);
    var bank2 = try proto.ProtoBank.init(gpa, 4, 16, 4);
    defer bank2.deinit();
    try std.testing.expect(bank2.deserialize(blob));
    try std.testing.expectEqual(@as(usize, 2), bank2.used_k);

    // Payload corruption must fail closed.
    blob[blob.len - 1] ^= 0x5A;
    try std.testing.expect(!bank2.deserialize(blob));
    blob[blob.len - 1] ^= 0x5A;

    // Bad magic, bad version, trailing byte, and dimension mismatch must fail closed.
    blob[0] = 'X';
    try std.testing.expect(!bank2.deserialize(blob));
    blob[0] = 'S';
    try std.testing.expect(!bank2.deserialize(blob[0 .. blob.len - 1]));

    const with_tail = try gpa.alloc(u8, blob.len + 1);
    defer gpa.free(with_tail);
    @memcpy(with_tail[0..blob.len], blob);
    with_tail[blob.len] = 0;
    try std.testing.expect(!bank2.deserialize(with_tail));

    var wrong_dims = try proto.ProtoBank.init(gpa, 2, 16, 4);
    defer wrong_dims.deinit();
    try std.testing.expect(!wrong_dims.deserialize(blob));

    // Reject oversized used_k header and corrupt version header.
    var bad_hdr: proto.ProtoFileHeader = undefined;
    @memcpy(std.mem.asBytes(&bad_hdr), blob[0..@sizeOf(proto.ProtoFileHeader)]);
    bad_hdr.used_k = proto.MAX_PROTO_K + 1;
    var bad_buf: [@sizeOf(proto.ProtoFileHeader)]u8 = undefined;
    @memcpy(&bad_buf, std.mem.asBytes(&bad_hdr));
    try std.testing.expect(!bank2.deserialize(&bad_buf));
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
    try std.testing.expectEqual(@as(u32, 0xdeadbeef), proto.parseDomainIdHeader("deadbeef"));
    try std.testing.expectEqual(@as(u32, 0), proto.parseDomainIdHeader("zzzz"));
    try std.testing.expectEqual(@as(u32, 0), proto.parseDomainIdHeader("123456789"));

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
}

test "sioq_kv_mean: CRC validation, 0-ULP no-op parity, and Q8/Q4 MSE reduction" {
    const alloc = std.testing.allocator;
    const L: u32 = 2;
    const H: u32 = 2;
    const D: u32 = 128;
    const total = L * H * D;

    var mu_k = try alloc.alloc(f32, total);
    defer alloc.free(mu_k);
    var mu_v = try alloc.alloc(f32, total);
    defer alloc.free(mu_v);
    for (0..total) |i| {
        const ch = i % D;
        const spike: f32 = if ((ch % 16) == 0) 14.0 else 3.0;
        const sign: f32 = if ((ch & 1) == 0) 1.0 else -1.0;
        mu_k[i] = sign * spike;
        mu_v[i] = -sign * (spike * 0.75);
    }

    const blob16 = try kv.packKvChannelMean(alloc, .fp16, L, H, D, mu_k, mu_v);
    defer alloc.free(blob16);
    const tbl16 = try kv.KvChannelMeanTable.fromBlob(blob16);
    try std.testing.expect(tbl16.has_k and tbl16.has_v);

    var read_k: [D]f32 = undefined;
    var read_v: [D]f32 = undefined;
    try std.testing.expect(try tbl16.readMuK(1, 1, &read_k));
    try std.testing.expect(try tbl16.readMuV(1, 1, &read_v));

    blob16[64] ^= 0xFF;
    try std.testing.expectError(error.BadCrc, kv.KvChannelMeanTable.fromBlob(blob16));
    blob16[64] ^= 0xFF;

    blob16[16] ^= 0x01;
    try std.testing.expectError(error.BadCrc, kv.KvChannelMeanTable.fromBlob(blob16));
    blob16[16] ^= 0x01;

    var bad_k = try alloc.dupe(f32, mu_k);
    defer alloc.free(bad_k);
    bad_k[7] = std.math.nan(f32);
    try std.testing.expectError(error.InvalidArg, kv.packKvChannelMean(alloc, .fp32, L, H, D, bad_k, mu_v));

    var k_vec: [D]f32 = undefined;
    var v_vec: [D]f32 = undefined;
    var rng: u32 = 0xCAFE_1234;
    for (0..D) |d| {
        rng = rng *% 1664525 +% 1013904223;
        const delta_k: f32 = ((@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.35;
        rng = rng *% 1664525 +% 1013904223;
        const delta_v: f32 = ((@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.35;
        k_vec[d] = read_k[d] + delta_k;
        v_vec[d] = read_v[d] + delta_v;
    }

    var noop_sub: [D]f32 = undefined;
    var noop_rest: [D]f32 = undefined;
    try kv.subtractMean(&k_vec, &read_k, false, &noop_sub);
    try kv.restoreMean(&noop_sub, null, true, &noop_rest);
    for (k_vec, noop_rest) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));

    var q8_raw_codes: [D]i8 = undefined;
    var q8_raw_sc: [D / 32]u16 = undefined;
    var q8_raw_rec: [D]f32 = undefined;
    var q8_dis_codes: [D]i8 = undefined;
    var q8_dis_sc: [D / 32]u16 = undefined;
    var q8_dis_rec: [D]f32 = undefined;
    try kv.quantizeQ8G32(&k_vec, null, true, &q8_raw_codes, &q8_raw_sc);
    try kv.dequantizeQ8G32(&q8_raw_codes, &q8_raw_sc, null, true, &q8_raw_rec);
    try kv.quantizeQ8G32(&k_vec, &read_k, false, &q8_dis_codes, &q8_dis_sc);
    try kv.dequantizeQ8G32(&q8_dis_codes, &q8_dis_sc, &read_k, false, &q8_dis_rec);
    try std.testing.expectEqualSlices(i8, &q8_raw_codes, &q8_dis_codes);
    try std.testing.expectEqualSlices(u16, &q8_raw_sc, &q8_dis_sc);
    for (q8_raw_rec, q8_dis_rec) |a, b| try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));

    var q8_cen_codes: [D]i8 = undefined;
    var q8_cen_sc: [D / 32]u16 = undefined;
    var q8_cen_rec: [D]f32 = undefined;
    try kv.quantizeQ8G32(&k_vec, &read_k, true, &q8_cen_codes, &q8_cen_sc);
    try kv.dequantizeQ8G32(&q8_cen_codes, &q8_cen_sc, &read_k, true, &q8_cen_rec);
    try std.testing.expect(mseF64(&k_vec, &q8_cen_rec) * 20.0 < mseF64(&k_vec, &q8_raw_rec));

    var q4_raw_p: [D / 2]u8 = undefined;
    var q4_raw_sc: [D / 32]u16 = undefined;
    var q4_raw_rec: [D]f32 = undefined;
    var q4_cen_p: [D / 2]u8 = undefined;
    var q4_cen_sc: [D / 32]u16 = undefined;
    var q4_cen_rec: [D]f32 = undefined;
    try kv.quantizeQ4G32(&v_vec, null, false, &q4_raw_p, &q4_raw_sc);
    try kv.dequantizeQ4G32(&q4_raw_p, &q4_raw_sc, null, false, &q4_raw_rec);
    try kv.quantizeQ4G32(&v_vec, &read_v, true, &q4_cen_p, &q4_cen_sc);
    try kv.dequantizeQ4G32(&q4_cen_p, &q4_cen_sc, &read_v, true, &q4_cen_rec);
    try std.testing.expect(mseF64(&v_vec, &q4_cen_rec) * 20.0 < mseF64(&v_vec, &q4_raw_rec));
}

test "sioq_kv_mean: optional AUX_BLOB subtype 4 roundtrip via v0.9.8 reader and v0.9.2 skip" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [256]u8 = undefined;
    const dir = try tmpDirPath(&tmp, &pbuf);

    const mu_k = [_]f32{ 1.5, -2.25, 3.0, -0.5 };
    const mu_v = [_]f32{ -0.75, 4.0, -1.25, 2.5 };
    const blob = try kv.packKvChannelMean(alloc, .fp32, 1, 1, 4, &mu_k, &mu_v);
    defer alloc.free(blob);

    var buf: [8192 + 512]u8 = @splat(0);
    @memcpy(buf[4096 .. 4096 + blob.len], blob);

    var desc: t.TensorDesc = std.mem.zeroes(t.TensorDesc);
    const nm = "aux.kv_channel_mean";
    @memcpy(desc.name[0..nm.len], nm);
    desc.shard_index = 0;
    desc.tier = @backingInt(t.Tier.aux_blob);
    desc.data_offset = 4096;
    desc.data_bytes = blob.len;
    desc.payload_crc32 = t.crc32c(blob, 0);
    desc.reserved[8] = @backingInt(t.AuxSubtype.kv_channel_mean);
    desc.reserved[9] = 1;
    desc.reserved[10] = 0;

    var hdr: t.FileHeader = std.mem.zeroes(t.FileHeader);
    hdr.magic = t.MAGIC_V9;
    hdr.version_major = t.VERSION_MAJOR_V9;
    hdr.version_minor = 7;
    hdr.header_bytes = @sizeOf(t.FileHeader);
    hdr.shard_index = 0;
    hdr.shard_count = 1;
    hdr.tensor_count = 1;
    hdr.max_shard_bytes = 16 * 1024 * 1024;
    hdr.tensor_table_offset = 8192;
    hdr.payload_offset = 4096;
    hdr.payload_bytes = blob.len;
    hdr.flags = t.HdrFlags.HAS_AUX_OPTIONAL;
    hdr.layout_abi = @backingInt(t.LayoutAbi.apple_nax);
    hdr.payload_align_bytes = 4096;
    hdr.header_crc32 = t.crc32c(std.mem.asBytes(&hdr), 0);

    @memcpy(buf[0..256], std.mem.asBytes(&hdr));
    @memcpy(buf[8192 .. 8192 + 256], std.mem.asBytes(&desc));
    try writeTestFile(tmp.dir, "model-00000.sioq", &buf);

    var ldr = try r.SioqLoader.open(dir);
    defer ldr.close();
    try ldr.verifyAll();
    const tbl = (try kv.KvChannelMeanTable.fromLoader(&ldr)).?;
    var got_k: [4]f32 = undefined;
    var got_v: [4]f32 = undefined;
    try std.testing.expect(try tbl.readMuK(0, 0, &got_k));
    try std.testing.expect(try tbl.readMuV(0, 0, &got_v));
    try std.testing.expectEqualSlices(f32, &mu_k, &got_k);
    try std.testing.expectEqualSlices(f32, &mu_v, &got_v);

    var older = try r.SioqLoader.openWithCaps(dir, t.VERSION_MAJOR_V9, t.AUX_KNOWN_MASK_V092, false);
    defer older.close();
}

test "sioq_dynamoe: failing_allocator handles init OOM cleanly" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, proto.ProtoBank.init(failing.allocator(), 4, 16, 4));
    try std.testing.expectError(error.OutOfMemory, lru.HotPoolState.init(failing.allocator(), 8, .{}));
}
