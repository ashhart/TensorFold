//! Host unit tests for SIQKV002 cross-backend KV transfer packing and unpacking.
const std = @import("std");
const Config = @import("config.zig").Config;
const g = @import("handoff/geometry.zig");
const hc = @import("handoff/codec.zig");
const fp4 = @import("handoff/fp4.zig");
const xfer = @import("sioq_kv_xfer.zig");
const Flag = xfer.Flag;
const header_bytes = xfer.header_bytes;
const metal_index_key_bytes = xfer.metal_index_key_bytes;
const cuda_ring_rows = xfer.cuda_ring_rows;
const cuda_page_tokens = xfer.cuda_page_tokens;
const encodeCudaRecord = xfer.encodeCudaRecord;
const encodeCudaIndex = xfer.encodeCudaIndex;
const metalIndexToCudaFp8 = xfer.metalIndexToCudaFp8;
const MetalSourceView = xfer.MetalSourceView;
const packFromMetal = xfer.packFromMetal;
const validateBlob = xfer.validateBlob;
const unpackToCuda = xfer.unpackToCuda;
const ratio2SourceCount = xfer.ratio2SourceCount;
const expectedPayloadBytes = xfer.expectedPayloadBytes;

// Host Unit Tests

test "P18 sioq-kv-xfer: fast FP8 record & KFP8 index encoders match handoff/synth bit-for-bit" {
    const synth = @import("handoff/synth.zig");
    var rng = synth.Rng.init(0x510C_4B56_0018);

    // 1. 64 random 512-dim rows + edge cases -> encodeCudaRecord == synth.encodeRecord
    for (0..64) |_| {
        var row: [512]u16 = undefined;
        for (&row) |*v| v.* = hc.f32ToBf16(rng.norm() * 12.0);
        var ref: [g.cuda_record_bytes]u8 = undefined;
        var fast: [g.cuda_record_bytes]u8 = undefined;
        synth.encodeRecord(&row, &ref);
        encodeCudaRecord(&row, &fast);
        try std.testing.expectEqualSlices(u8, &ref, &fast);
    }
    // Edge case: all zeros
    var zeros: [512]u16 = @splat(0);
    var ref_z: [g.cuda_record_bytes]u8 = undefined;
    var fast_z: [g.cuda_record_bytes]u8 = undefined;
    synth.encodeRecord(&zeros, &ref_z);
    encodeCudaRecord(&zeros, &fast_z);
    try std.testing.expectEqualSlices(u8, &ref_z, &fast_z);

    // 2. 64 random 128-dim index rows -> encodeCudaIndex == synth.encodeIndex
    for (0..64) |_| {
        var ix: [128]u16 = undefined;
        for (&ix) |*v| v.* = hc.f32ToBf16(rng.norm() * 4.0);
        var ref_ix: [g.cuda_index_fp8_bytes]u8 = undefined;
        var fast_ix: [g.cuda_index_fp8_bytes]u8 = undefined;
        _ = synth.encodeIndex(&ix, &ref_ix);
        encodeCudaIndex(&ix, &fast_ix);
        try std.testing.expectEqualSlices(u8, &ref_ix, &fast_ix);
    }
}

test "P18 sioq-kv-xfer: Metal -> SIQKV002 (FP8 & BF16) -> CUDA roundtrip, split TP2, CRC & adapter-tag rejection" {
    const t = std.testing;
    const gpa = t.allocator;
    const synth = @import("handoff/synth.zig");
    const c: Config = .{};
    try c.validateRelease();

    var rng = synth.Rng.init(0xD541_1818);
    // Test odd length > 256 (exercises partial last page, carry extraction, and ring wrap!)
    const token_count: u32 = 385;
    const win_slots: u32 = c.window + 32; // 160 (Metal's windowSlots)
    const tokens = try gpa.alloc(u32, token_count);
    defer gpa.free(tokens);
    for (tokens, 0..) |*tok, i| tok.* = @intCast((i * 131 + 17) % c.vocab);

    // Synthesize Metal mirrored SWA windows for all 40 layers
    const win_bufs = try gpa.alloc([]u8, c.layers);
    defer {
        for (win_bufs) |b| gpa.free(b);
        gpa.free(win_bufs);
    }
    var expected_last_swa: [512]u16 = undefined;
    for (0..c.layers) |l| {
        const b = try gpa.alloc(u8, 2 * @as(usize, win_slots) * 1024);
        @memset(b, 0);
        const start_p = token_count - c.window;
        for (start_p..token_count) |p| {
            var row: [512]u16 = undefined;
            synth.genRow(&rng, &row);
            if (l == 39 and p == token_count - 1) expected_last_swa = row;
            const s0: usize = p % win_slots;
            hc.storeRow(512, &row, b[s0 * 1024 ..][0..1024]);
            hc.storeRow(512, &row, b[(s0 + win_slots) * 1024 ..][0..1024]);
        }
        win_bufs[l] = b;
    }

    // Synthesize Metal compressed pools, FP4 index keys, and ratio-2 carries
    const sources = c.kv_sources.items();
    var src_views: [4]MetalSourceView = undefined;
    var pool_allocs: [4][]u8 = undefined;
    var key_allocs: [4][]u8 = undefined;
    var carry_allocs: [4][]u8 = undefined;
    defer {
        for (0..4) |si| {
            gpa.free(pool_allocs[si]);
            gpa.free(key_allocs[si]);
            if (carry_allocs[si].len > 0) gpa.free(carry_allocs[si]);
        }
    }
    var expected_l20_last: [512]u16 = undefined;
    var expected_l20_ix_last: [128]u16 = undefined;
    for (sources, 0..) |src_layer, si| {
        const ratio = c.compressRatio(src_layer);
        const rows: usize = token_count / ratio;
        pool_allocs[si] = try gpa.alloc(u8, (rows + 1) * 1024);
        key_allocs[si] = try gpa.alloc(u8, (rows + 1) * metal_index_key_bytes);
        @memset(pool_allocs[si], 0);
        @memset(key_allocs[si], 0);
        for (0..rows) |r| {
            var prow: [512]u16 = undefined;
            synth.genRow(&rng, &prow);
            hc.storeRow(512, &prow, pool_allocs[si][r * 1024 ..][0..1024]);
            var irow: [128]u16 = undefined;
            synth.genIndex(&rng, &irow);
            try fp4.releaseIndexKey(&irow, key_allocs[si][r * metal_index_key_bytes ..][0..metal_index_key_bytes]);
            if (src_layer == 20 and r == rows - 1) {
                expected_l20_last = prow;
                expected_l20_ix_last = irow;
            }
        }
        if (ratio == 2) {
            carry_allocs[si] = try gpa.alloc(u8, 4 * 512 * 4);
            const f = std.mem.bytesAsSlice(f32, carry_allocs[si]);
            for (0..512) |d| {
                f[d] = @as(f32, @floatFromInt(si + 1)) + @as(f32, @floatFromInt(d)) * 0.01; // kv[0]
                f[512 + d] = -99.0; // kv[1] (must NOT leak into CUDA even-slot carry)
                f[1024 + d] = @as(f32, @floatFromInt(si + 10)) - @as(f32, @floatFromInt(d)) * 0.005; // sc[0]
                f[1536 + d] = -77.0; // sc[1]
            }
        } else {
            carry_allocs[si] = &.{};
        }
        src_views[si] = .{
            .layer = src_layer,
            .pool_bf16 = pool_allocs[si],
            .keys_fp4 = key_allocs[si],
            .carry_metal = carry_allocs[si],
        };
    }

    // Pack both compact FP8 and lossless BF16 blobs and verify exact CUDA unpack
    for ([_]bool{ true, false }) |compact_fp8| {
        const blob = try packFromMetal(gpa, &c, .{
            .windows = win_bufs,
            .window_slots = win_slots,
            .sources = &src_views,
            .tokens = tokens,
            .adapter_tag = 0,
            .compact_fp8 = compact_fp8,
        });
        defer gpa.free(blob);

        // Unpack for replicated TP2 rank 0
        var unp0 = try unpackToCuda(gpa, &c, blob, 0, 2, 0, false);
        defer unp0.deinit(gpa);
        try t.expectEqualSlices(u32, tokens, unp0.tokens);

        // Verify L39 last SWA row decodes back identically!
        const last_ring: usize = (token_count - 1) % cuda_ring_rows;
        var dec_swa: [512]u16 = undefined;
        try hc.decodeComp(
            unp0.swa_v[39][last_ring * g.cuda_values_bytes ..][0..g.cuda_values_bytes],
            unp0.swa_s[39][last_ring * g.cuda_scale_bytes ..][0..g.cuda_scale_bytes],
            &dec_swa,
        );
        try t.expectEqualSlices(u16, &expected_last_swa, &dec_swa);

        // Verify L20 last compressed row and index key decode back identically!
        const last_pg: usize = (token_count - 1) / cuda_page_tokens;
        const last_in_pg: usize = (token_count - 1) % cuda_page_tokens;
        const comp20_off = (last_pg * cuda_page_tokens + last_in_pg) * g.cuda_record_bytes;
        var dec_comp: [512]u16 = undefined;
        try hc.decodeRecord(unp0.family_pages[6][comp20_off..][0..g.cuda_record_bytes], &dec_comp);
        try t.expectEqualSlices(u16, &expected_l20_last, &dec_comp);

        const ix20_off = (last_pg * cuda_page_tokens + last_in_pg) * g.cuda_index_fp8_bytes;
        var dec_ix: [128]u16 = undefined;
        try hc.decodeIndexFp8(unp0.family_pages[7][ix20_off..][0..g.cuda_index_fp8_bytes], &dec_ix);
        try t.expectEqualSlices(u16, &expected_l20_ix_last, &dec_ix);

        // Verify carry extraction (kv[0] and sc[0] only, no kv[1]/sc[1] bleed)
        const c0 = std.mem.bytesAsSlice(f32, unp0.carries[0]);
        try t.expectApproxEqAbs(@as(f32, 1.0), c0[0], 1e-6);
        try t.expectApproxEqAbs(@as(f32, 10.0), c0[512], 1e-6);

        // Verify KV_SPLIT=1 TP2 sharding across rank 0 (page 0) and rank 1 (page 1)
        var s0 = try unpackToCuda(gpa, &c, blob, 0, 2, 0, true);
        defer s0.deinit(gpa);
        var s1 = try unpackToCuda(gpa, &c, blob, 0, 2, 1, true);
        defer s1.deinit(gpa);
        try t.expectEqualSlices(u32, &.{0}, s0.family_logical[6]);
        try t.expectEqualSlices(u32, &.{1}, s1.family_logical[6]);
        // Index keys stay replicated on both ranks
        try t.expectEqualSlices(u32, &.{ 0, 1 }, s0.family_logical[7]);
        try t.expectEqualSlices(u32, &.{ 0, 1 }, s1.family_logical[7]);
        // Rank 1 owns page 1 of comp.20 -> verify last row matches on rank 1!
        const r1_off = last_in_pg * g.cuda_record_bytes;
        var dec_r1: [512]u16 = undefined;
        try hc.decodeRecord(s1.family_pages[6][r1_off..][0..g.cuda_record_bytes], &dec_r1);
        try t.expectEqualSlices(u16, &expected_l20_last, &dec_r1);

        // Fail-closed adapter-tag isolation (Base vs LoRA)
        try t.expectError(error.AdapterMismatch, validateBlob(&c, blob, 0x1234_5678));

        // Fail-closed corruption checks: flip 1 bit in header and 1 bit in payload
        var bad_hdr = try gpa.dupe(u8, blob);
        defer gpa.free(bad_hdr);
        bad_hdr[20] ^= 1;
        try t.expectError(error.CorruptHeader, validateBlob(&c, bad_hdr, 0));

        var bad_pay = try gpa.dupe(u8, blob);
        defer gpa.free(bad_pay);
        bad_pay[header_bytes + 12] ^= 1;
        try t.expectError(error.CorruptPayload, validateBlob(&c, bad_pay, 0));
    }

    // Wire-size sanity check at 4K, 16K, and 32K (compact FP8 vs BF16)
    const fp8_flags = Flag.comp_fp8 | Flag.swa_fp8 | Flag.has_carries;
    const sz_16k_fp8 = header_bytes + expectedPayloadBytes(&c, 16384, fp8_flags);
    const sz_16k_bf16 = header_bytes + expectedPayloadBytes(&c, 16384, Flag.has_carries);
    // Compact FP8 at 16K: ~28.4 MiB; BF16 at 16K: ~47.7 MiB
    try t.expect(sz_16k_fp8 > 27 * 1024 * 1024 and sz_16k_fp8 < 30 * 1024 * 1024);
    try t.expect(sz_16k_bf16 > 46 * 1024 * 1024 and sz_16k_bf16 < 49 * 1024 * 1024);
}
