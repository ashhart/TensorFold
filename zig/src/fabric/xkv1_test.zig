//! Host unit tests for lossless XKV1 wire framing, two-segment dedup, and fail-closed OECP_ERR refusals.
const std = @import("std");
const xkv1 = @import("xkv1.zig");
const t = std.testing;

fn sampleVocab(seed: u8) [32]u8 {
    var out: [32]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = seed ^ @as(u8, @truncate(i *% 17 +% 3));
    return out;
}

test "xkv1: lossless f32, f16, and bf16 full_attn round trips are bit-exact" {
    const a = t.allocator;
    const vocab = sampleVocab(0x21);
    const k_bytes = [_]u8{ 0x01, 0x3c, 0x00, 0xbf, 0x7f, 0x42, 0x10, 0x99 };
    const v_bytes = [_]u8{ 0x80, 0x3f, 0x22, 0x11, 0x55, 0xaa, 0xfe, 0x01 };
    for ([_]xkv1.Dtype{ .f32, .f16, .bf16 }) |dt| {
        const hdr: xkv1.Header = .{
            .dtype = dt,
            .state_kind = .full_attn,
            .rope_style = .neox,
            .head_order = .canonical,
            .num_layers = 4,
            .kv_heads = 2,
            .head_dim = 64,
            .total_tokens = 16,
            .vocab_fingerprint = vocab,
        };
        const chunks = [_]xkv1.Chunk{
            .{
                .layer_index = 0,
                .part_kind = .kv_keys,
                .dtype = dt,
                .token_start = 0,
                .token_count = 16,
                .payload = &k_bytes,
            },
            .{
                .layer_index = 0,
                .part_kind = .kv_values,
                .dtype = dt,
                .token_start = 0,
                .token_count = 16,
                .payload = &v_bytes,
            },
        };
        const encoded = (try xkv1.encodeStream(a, hdr, &chunks, .{})).ok;
        defer a.free(encoded);
        const contract: xkv1.Contract = .{
            .vocab_fingerprint = vocab,
            .state_kind = .full_attn,
            .rope_style = .neox,
            .head_order = .canonical,
            .num_layers = 4,
            .kv_heads = 2,
            .head_dim = 64,
        };
        var decoded = (try xkv1.decodeStream(a, encoded, contract, .{})).ok;
        defer decoded.deinit(a);
        try t.expectEqual(dt, decoded.header.dtype);
        try t.expectEqual(@as(usize, 2), decoded.chunks.len);
        try t.expectEqualSlices(u8, &k_bytes, decoded.chunks[0].payload);
        try t.expectEqualSlices(u8, &v_bytes, decoded.chunks[1].payload);
    }
}

test "xkv1: hybrid gdn_recurrent and mla_latent streams round-trip with mixed lossless chunk dtypes" {
    const a = t.allocator;
    const vocab = sampleVocab(0x55);
    const rec_fp32 = [_]u8{ 0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40 };
    const conv_bf16 = [_]u8{ 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40 };
    const gdn_hdr: xkv1.Header = .{
        .dtype = .bf16,
        .state_kind = .gdn_recurrent,
        .rope_style = .neox,
        .head_order = .lhdt,
        .num_layers = 64,
        .kv_heads = 4,
        .head_dim = 256,
        .total_tokens = 128,
        .vocab_fingerprint = vocab,
    };
    const gdn_chunks = [_]xkv1.Chunk{
        .{ .layer_index = 0, .part_kind = .gdn_recurrent, .dtype = .f32, .payload = &rec_fp32 },
        .{ .layer_index = 0, .part_kind = .gdn_conv_tail, .dtype = .bf16, .payload = &conv_bf16 },
        .{
            .layer_index = 3,
            .part_kind = .kv_keys,
            .dtype = .bf16,
            .token_start = 0,
            .token_count = 128,
            .payload = &conv_bf16,
        },
    };
    const gdn_wire = (try xkv1.encodeStream(a, gdn_hdr, &gdn_chunks, .{})).ok;
    defer a.free(gdn_wire);
    var gdn_dec = (try xkv1.decodeStream(a, gdn_wire, .{
        .vocab_fingerprint = vocab,
        .state_kind = .gdn_recurrent,
        .rope_style = .neox,
        .head_order = .lhdt,
        .num_layers = 64,
        .kv_heads = 4,
        .head_dim = 256,
    }, .{})).ok;
    defer gdn_dec.deinit(a);
    try t.expectEqual(xkv1.Dtype.f32, gdn_dec.chunks[0].dtype);
    try t.expectEqual(xkv1.Dtype.bf16, gdn_dec.chunks[1].dtype);
    try t.expectEqualSlices(u8, &rec_fp32, gdn_dec.chunks[0].payload);

    const mla_hdr: xkv1.Header = .{
        .dtype = .bf16,
        .state_kind = .mla_latent,
        .rope_style = .mla_decoupled,
        .head_order = .canonical,
        .num_layers = 32,
        .kv_heads = 1,
        .head_dim = 64,
        .latent_dim = 512,
        .total_tokens = 64,
        .vocab_fingerprint = vocab,
    };
    const mla_chunks = [_]xkv1.Chunk{
        .{
            .layer_index = 0,
            .part_kind = .mla_latent,
            .dtype = .bf16,
            .token_start = 0,
            .token_count = 64,
            .payload = &conv_bf16,
        },
        .{
            .layer_index = 0,
            .part_kind = .mla_rope_k,
            .dtype = .bf16,
            .token_start = 0,
            .token_count = 64,
            .payload = &conv_bf16,
        },
    };
    const mla_wire = (try xkv1.encodeStream(a, mla_hdr, &mla_chunks, .{})).ok;
    defer a.free(mla_wire);
    var mla_dec = (try xkv1.decodeStream(a, mla_wire, .{
        .vocab_fingerprint = vocab,
        .state_kind = .mla_latent,
        .rope_style = .mla_decoupled,
        .head_order = .canonical,
        .num_layers = 32,
        .kv_heads = 1,
        .head_dim = 64,
        .latent_dim = 512,
    }, .{})).ok;
    defer mla_dec.deinit(a);
    try t.expectEqual(xkv1.PartKind.mla_latent, mla_dec.chunks[0].part_kind);
    try t.expectEqual(xkv1.PartKind.mla_rope_k, mla_dec.chunks[1].part_kind);
}

test "xkv1: two-segment prefix_hash and tail_offset_tokens deduplicate cached prefix and reject mismatch" {
    const a = t.allocator;
    const vocab = sampleVocab(0x7a);
    const prefix = xkv1.prefixHash(&.{ 10, 20, 30, 40 });
    const other_prefix = xkv1.prefixHash(&.{ 10, 20, 30, 41 });
    const tail_payload = [_]u8{ 0xde, 0xad, 0xbe, 0xef };
    const hdr: xkv1.Header = .{
        .dtype = .bf16,
        .state_kind = .sliding_attn,
        .rope_style = .neox,
        .head_order = .lhtd,
        .num_layers = 2,
        .kv_heads = 2,
        .head_dim = 128,
        .total_tokens = 200,
        .tail_offset_tokens = 150,
        .vocab_fingerprint = vocab,
        .prefix_hash = prefix,
    };
    try t.expectEqual(@as(u32, 50), hdr.tailTokens());
    const bad_prefix_chunk = [_]xkv1.Chunk{.{
        .layer_index = 0,
        .part_kind = .kv_keys,
        .dtype = .bf16,
        .token_start = 100,
        .token_count = 50,
        .payload = &tail_payload,
    }};
    const bad_seg = (try xkv1.encodeStream(a, hdr, &bad_prefix_chunk, .{})).err;
    try t.expectEqual(xkv1.OecpError.invalid_segment, bad_seg);

    const tail_chunks = [_]xkv1.Chunk{.{
        .layer_index = 0,
        .part_kind = .kv_keys,
        .dtype = .bf16,
        .token_start = 150,
        .token_count = 50,
        .payload = &tail_payload,
    }};
    const wire = (try xkv1.encodeStream(a, hdr, &tail_chunks, .{})).ok;
    defer a.free(wire);
    const good_contract: xkv1.Contract = .{
        .vocab_fingerprint = vocab,
        .state_kind = .sliding_attn,
        .rope_style = .neox,
        .head_order = .lhtd,
        .num_layers = 2,
        .kv_heads = 2,
        .head_dim = 128,
        .expected_prefix_hash = prefix,
    };
    var ok = (try xkv1.decodeStream(a, wire, good_contract, .{})).ok;
    defer ok.deinit(a);
    try t.expect(ok.header.isTwoSegment());
    try t.expectEqual(@as(u32, 150), ok.header.tail_offset_tokens);

    var wrong_prefix = good_contract;
    wrong_prefix.expected_prefix_hash = other_prefix;
    try t.expectEqual(xkv1.OecpError.prefix_hash_mismatch, (try xkv1.decodeStream(a, wire, wrong_prefix, .{})).err);

    var zero_prefix_hdr = hdr;
    zero_prefix_hdr.prefix_hash = @splat(0);
    const zero_err = (try xkv1.encodeStream(a, zero_prefix_hdr, &tail_chunks, .{})).err;
    try t.expectEqual(xkv1.OecpError.invalid_segment, zero_err);
}

test "xkv1: lossy f8e4m3 and q8_0 are refused by default and allowed only on explicit opt-in" {
    const a = t.allocator;
    const vocab = sampleVocab(0x33);
    const payload = [_]u8{ 1, 2, 3, 4 };
    for ([_]xkv1.Dtype{ .f8e4m3, .q8_0 }) |lossy| {
        const hdr: xkv1.Header = .{
            .dtype = lossy,
            .state_kind = .full_attn,
            .rope_style = .neox,
            .head_order = .canonical,
            .num_layers = 2,
            .kv_heads = 2,
            .head_dim = 64,
            .total_tokens = 4,
            .vocab_fingerprint = vocab,
        };
        const chunks = [_]xkv1.Chunk{.{
            .layer_index = 0,
            .part_kind = .kv_keys,
            .dtype = lossy,
            .token_start = 0,
            .token_count = 4,
            .payload = &payload,
        }};
        const denied = (try xkv1.encodeStream(a, hdr, &chunks, .{})).err;
        try t.expectEqual(xkv1.OecpError.lossy_dtype_rejected, denied);
        try t.expectEqualStrings("OECP_ERR_LOSSY_DTYPE_REJECTED", denied.code());

        const opted_in = (try xkv1.encodeStream(a, hdr, &chunks, .{ .allow_lossy = true })).ok;
        defer a.free(opted_in);
        try t.expectEqual(xkv1.OecpError.lossy_dtype_rejected, (try xkv1.decodeStream(a, opted_in, null, .{})).err);
        var dec = (try xkv1.decodeStream(a, opted_in, null, .{ .allow_lossy = true })).ok;
        defer dec.deinit(a);
        try t.expectEqual(lossy, dec.header.dtype);

        var mixed_hdr = hdr;
        mixed_hdr.dtype = .bf16;
        try t.expectEqual(xkv1.OecpError.lossy_dtype_rejected, (try xkv1.encodeStream(a, mixed_hdr, &chunks, .{})).err);
    }
}

test "xkv1: fail-closed refusals catch CRC corruption, contract mismatches, chunk order, and truncation" {
    const a = t.allocator;
    const vocab = sampleVocab(0x90);
    const payload = [_]u8{ 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff };
    const hdr: xkv1.Header = .{
        .dtype = .bf16,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .num_layers = 2,
        .kv_heads = 2,
        .head_dim = 64,
        .total_tokens = 8,
        .vocab_fingerprint = vocab,
    };
    const chunks = [_]xkv1.Chunk{
        .{
            .layer_index = 0,
            .part_kind = .kv_keys,
            .dtype = .bf16,
            .token_start = 0,
            .token_count = 8,
            .payload = &payload,
        },
        .{
            .layer_index = 0,
            .part_kind = .kv_values,
            .dtype = .bf16,
            .token_start = 0,
            .token_count = 8,
            .payload = &payload,
        },
    };
    const wire = (try xkv1.encodeStream(a, hdr, &chunks, .{})).ok;
    defer a.free(wire);
    const base_contract: xkv1.Contract = .{
        .vocab_fingerprint = vocab,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .num_layers = 2,
        .kv_heads = 2,
        .head_dim = 64,
    };

    const trunc = (try xkv1.decodeStream(a, wire[0 .. wire.len - 1], base_contract, .{})).err;
    try t.expectEqual(xkv1.OecpError.truncated, trunc);

    const mut = try a.dupe(u8, wire);
    defer a.free(mut);
    mut[0] = 'Z';
    try t.expectEqual(xkv1.OecpError.bad_magic, (try xkv1.decodeStream(a, mut, base_contract, .{})).err);

    @memcpy(mut, wire);
    mut[4] = 9;
    try t.expectEqual(xkv1.OecpError.unsupported_version, (try xkv1.decodeStream(a, mut, base_contract, .{})).err);

    @memcpy(mut, wire);
    mut[50] ^= 0x01;
    try t.expectEqual(xkv1.OecpError.crc_mismatch, (try xkv1.decodeStream(a, mut, base_contract, .{})).err);

    @memcpy(mut, wire);
    mut[wire.len - 1] ^= 0x80;
    try t.expectEqual(xkv1.OecpError.crc_mismatch, (try xkv1.decodeStream(a, mut, base_contract, .{})).err);

    @memcpy(mut, wire);
    const c1_off = xkv1.header_bytes;
    std.mem.writeInt(u32, mut[c1_off + 4 ..][0..4], 5, .little);
    try t.expectEqual(xkv1.OecpError.chunk_order, (try xkv1.decodeStream(a, mut, base_contract, .{})).err);

    var bad_vocab = base_contract;
    bad_vocab.vocab_fingerprint[0] ^= 1;
    try t.expectEqual(xkv1.OecpError.vocab_mismatch, (try xkv1.decodeStream(a, wire, bad_vocab, .{})).err);

    var bad_rope = base_contract;
    bad_rope.rope_style = .gptj;
    try t.expectEqual(xkv1.OecpError.rope_style_mismatch, (try xkv1.decodeStream(a, wire, bad_rope, .{})).err);

    var bad_order = base_contract;
    bad_order.head_order = .lthd;
    try t.expectEqual(xkv1.OecpError.head_order_mismatch, (try xkv1.decodeStream(a, wire, bad_order, .{})).err);

    var bad_geom = base_contract;
    bad_geom.head_dim = 128;
    try t.expectEqual(xkv1.OecpError.geometry_mismatch, (try xkv1.decodeStream(a, wire, bad_geom, .{})).err);

    const trailing = try std.mem.concat(a, u8, &.{ wire, &.{0} });
    defer a.free(trailing);
    try t.expectEqual(xkv1.OecpError.payload_size, (try xkv1.decodeStream(a, trailing, base_contract, .{})).err);
}

test "xkv1: refuses hostile chunk_count and total_payload_bytes before any descriptor allocation" {
    const vocab = sampleVocab(0xd1);
    const hostile_hdr: xkv1.Header = .{
        .dtype = .bf16,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .num_layers = 2,
        .kv_heads = 2,
        .head_dim = 64,
        .total_tokens = 16,
        .chunk_count = std.math.maxInt(u32),
        .vocab_fingerprint = vocab,
        .total_payload_bytes = 0,
    };
    const raw_max_chunks = xkv1.packHeader(hostile_hdr);
    const res_chunks = try xkv1.decodeStream(t.failing_allocator, &raw_max_chunks, null, .{});
    try t.expectEqual(xkv1.OecpError.truncated, res_chunks.err);

    var huge_payload_hdr = hostile_hdr;
    huge_payload_hdr.chunk_count = 0;
    huge_payload_hdr.total_payload_bytes = std.math.maxInt(u64);
    const raw_huge_payload = xkv1.packHeader(huge_payload_hdr);
    const res_payload = try xkv1.decodeStream(t.failing_allocator, &raw_huge_payload, null, .{});
    try t.expectEqual(xkv1.OecpError.truncated, res_payload.err);

    var overflow_hdr = hostile_hdr;
    overflow_hdr.chunk_count = 1;
    overflow_hdr.total_payload_bytes = std.math.maxInt(u64) - 8;
    var raw_overflow: [xkv1.header_bytes + xkv1.chunk_header_bytes]u8 = @splat(0);
    const packed_ov = xkv1.packHeader(overflow_hdr);
    @memcpy(raw_overflow[0..xkv1.header_bytes], &packed_ov);
    const res_ov = try xkv1.decodeStream(t.failing_allocator, &raw_overflow, null, .{});
    try t.expectEqual(xkv1.OecpError.payload_size, res_ov.err);
}
