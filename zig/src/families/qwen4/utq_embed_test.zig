//! End-to-end host tests for UTQ compressed `embed_tokens` admission, headers, and row decode.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const utq = core.utq;
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const utq_serve = @import("utq_serve.zig");
const embed = @import("input_embedding.zig");
const Reader = @import("reader.zig").Reader;

test "utq_embed: compressed trellis embed_tokens passes verifyOpen, weights.headers, and bit-exact row decode" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // MoE: 2x128x128 (4x16 tiles, 24 u32/tile); embed/lm_head: 32x128 (1x16 tiles, 24 u32/tile).
    const moe_w: usize = 2 * 4 * 16 * 24 * 4;
    const moe_s: usize = 2 * 128 * 4;
    const w_bytes: usize = 16 * 24 * 4;
    const s_bytes: usize = 32 * 4;
    const g_bytes: usize = 16;
    const o0: usize = 0;
    const o1: usize = o0 + moe_w;
    const o2: usize = o1 + moe_s;
    const o3: usize = o2 + g_bytes;
    const o4: usize = o3 + moe_w;
    const o5: usize = o4 + moe_s;
    const o6: usize = o5 + moe_w;
    const o7: usize = o6 + moe_s;
    const o8: usize = o7 + g_bytes;
    const o9: usize = o8 + w_bytes;
    const o10: usize = o9 + s_bytes;
    const o11: usize = o10 + g_bytes;
    const o12: usize = o11 + w_bytes;
    const o13: usize = o12 + s_bytes;
    const utq_total: usize = o13 + g_bytes;

    const utq_hdr = try std.fmt.allocPrint(
        gpa,
        "{{\"__metadata__\":{{\"format\":\"utq.v1\",\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
            "\"codebook_id\":\"0\",\"bpw_x2\":\"6\",\"min_reader_version\":\"1\"," ++
            "\"required_features_json\":\"[\\\"lsb_ring\\\",\\\"embedding\\\"]\"," ++
            "\"kind_map_json\":\"{{\\\"model.layers.0.mlp.experts.gate_proj\\\":\\\"moe\\\"," ++
            "\\\"model.layers.0.mlp.experts.up_proj\\\":\\\"moe\\\"," ++
            "\\\"model.layers.0.mlp.experts.down_proj\\\":\\\"moe\\\"," ++
            "\\\"lm_head\\\":\\\"dense\\\",\\\"model.embed_tokens\\\":\\\"embedding\\\"}}\"," ++
            "\"signs_alias_json\":\"{{\\\"model.layers.0.mlp.experts.up_proj\\\":\\\"model.layers.0.mlp.experts.gate_proj.signs\\\"}}\"}}," ++
            "\"model.layers.0.mlp.experts.gate_proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[2,4,16,24],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.0.mlp.experts.gate_proj.scales\":{{\"dtype\":\"F32\",\"shape\":[2,128],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.0.mlp.experts.gate_proj.signs\":{{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.0.mlp.experts.up_proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[2,4,16,24],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.0.mlp.experts.up_proj.scales\":{{\"dtype\":\"F32\",\"shape\":[2,128],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.0.mlp.experts.down_proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[2,4,16,24],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.0.mlp.experts.down_proj.scales\":{{\"dtype\":\"F32\",\"shape\":[2,128],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.0.mlp.experts.down_proj.signs\":{{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}," ++
            "\"lm_head.trellis\":{{\"dtype\":\"U32\",\"shape\":[1,16,24],\"data_offsets\":[{d},{d}]}}," ++
            "\"lm_head.scales\":{{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[{d},{d}]}}," ++
            "\"lm_head.signs\":{{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.embed_tokens.trellis\":{{\"dtype\":\"U32\",\"shape\":[1,16,24],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.embed_tokens.scales\":{{\"dtype\":\"F32\",\"shape\":[32],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.embed_tokens.signs\":{{\"dtype\":\"U32\",\"shape\":[4],\"data_offsets\":[{d},{d}]}}}}",
        .{ o0, o1, o1, o2, o2, o3, o3, o4, o4, o5, o5, o6, o6, o7, o7, o8, o8, o9, o9, o10, o10, o11, o11, o12, o12, o13, o13, utq_total },
    );
    defer gpa.free(utq_hdr);
    var utq_buf = try gpa.alloc(u8, 8 + utq_hdr.len + utq_total);
    defer gpa.free(utq_buf);
    std.mem.writeInt(u64, utq_buf[0..8], utq_hdr.len, .little);
    @memcpy(utq_buf[8..][0..utq_hdr.len], utq_hdr);
    var prng: std.Random.DefaultPrng = .init(42);
    prng.random().bytes(utq_buf[8 + utq_hdr.len ..]);
    for (0..32) |r| {
        const sc_off = 8 + utq_hdr.len + o12 + r * 4;
        std.mem.writeInt(u32, utq_buf[sc_off..][0..4], @bitCast(@as(f32, 0.25)), .little);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "model-utq.safetensors", .data = utq_buf });
    var ud: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(utq_buf, &ud, .{});
    const utq_sha = std.fmt.bytesToHex(ud, .lower);

    const pt_hdr = "{\"__metadata__\":{\"utq_role\":\"passthrough\"}," ++
        "\"model.layers.0.mlp.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[2,128],\"data_offsets\":[0,512]}}";
    var pt_buf = try gpa.alloc(u8, 8 + pt_hdr.len + 512);
    defer gpa.free(pt_buf);
    std.mem.writeInt(u64, pt_buf[0..8], pt_hdr.len, .little);
    @memcpy(pt_buf[8..][0..pt_hdr.len], pt_hdr);
    @memset(pt_buf[8 + pt_hdr.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-pt.safetensors", .data = pt_buf });
    var pd: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(pt_buf, &pd, .{});
    const pt_sha = std.fmt.bytesToHex(pd, .lower);

    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
    const manifest = try std.fmt.allocPrint(
        gpa,
        "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
            "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false," ++
            "\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\"," ++
            "\"required_features\":[\"lsb_ring\",\"embedding\"],\"passthrough_shards\":[\"model-pt.safetensors\"]," ++
            "\"shard_sha256\":{{\"model-utq.safetensors\":\"{s}\",\"model-pt.safetensors\":\"{s}\"}}," ++
            "\"tensors\":{{" ++
            "\"model.layers.0.mlp.experts.gate_proj\":{{\"kind\":\"moe\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[2,128,128],\"shard\":\"model-utq.safetensors\"}}," ++
            "\"model.layers.0.mlp.experts.up_proj\":{{\"kind\":\"moe\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[2,128,128],\"shard\":\"model-utq.safetensors\",\"signs_alias\":\"model.layers.0.mlp.experts.gate_proj.signs\"}}," ++
            "\"model.layers.0.mlp.experts.down_proj\":{{\"kind\":\"moe\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[2,128,128],\"shard\":\"model-utq.safetensors\"}}," ++
            "\"lm_head\":{{\"kind\":\"dense\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[32,128],\"shard\":\"model-utq.safetensors\"}}," ++
            "\"model.embed_tokens\":{{\"kind\":\"embedding\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[32,128],\"shard\":\"model-utq.safetensors\"}}" ++
            "}}}}",
        .{ utq_sha, pt_sha },
    );
    defer gpa.free(manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = manifest });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    var c: cfg.Config = undefined;
    c.layers = 1;
    c.hidden = 128;
    c.intermediate = 128;
    c.experts = 2;
    c.top_k = 1;
    c.vocab = 32;
    c.ple_count = 0;
    c.streams = 1;
    c.context = 256;
    c.tie_embeddings = false;
    c.text = .empty;
    var p: cfg.Problem = .{};
    var cp = try utq_serve.verifyOpenPlan(gpa, io, dir, &c, &p);
    defer cp.deinit();

    // weights.headers accepts trellis .embedding and refuses int8_gs64 .embedding.
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const map = try st.parseHeader(arena.allocator(), utq_hdr, utq_total);
    try weights.headers("model.embed_tokens", .{
        .role = .embedding,
        .shape = .{ .rank = 2, .dims = .{ 32, 128, 1 } },
        .utq_checkpoint = true,
    }, map, &p);
    const i8_hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"I8\",\"shape\":[32,128],\"data_offsets\":[0,4096]}," ++
        "\"model.embed_tokens.weight_scale\":{\"dtype\":\"F16\",\"shape\":[32,2],\"data_offsets\":[4096,4224]}}";
    const i8_map = try st.parseHeader(arena.allocator(), i8_hdr, 4224);
    try std.testing.expectError(error.UnsupportedQwen4, weights.headers("model.embed_tokens", .{
        .role = .embedding,
        .shape = .{ .rank = 2, .dims = .{ 32, 128, 1 } },
        .utq_checkpoint = true,
    }, i8_map, &p));

    // Trellis.open borrows mapped checkpoint slices through Reader and validates the namespace stem.
    const ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    var r: Reader = .{
        .a = gpa,
        .checkpoint = ck,
        .header = .empty,
        .namespace = .causal,
        .stats = .{},
    };
    defer r.close();
    const t = cp.getTrellis("embed_tokens").?;
    const table = try embed.Trellis.open(&r, t);
    const ref_rows = try utq.format.embeddingLookupF64(
        gpa,
        table.words,
        table.scales,
        table.signs,
        table.n_rt,
        table.n_cb,
        table.bpw_x2,
        table.cb,
        32,
        128,
        &.{ 0, 7, 31 },
    );
    defer {
        for (ref_rows) |row| gpa.free(row);
        gpa.free(ref_rows);
    }
    var got: [128]u16 = undefined;
    for ([_]usize{ 0, 7, 31 }, 0..) |tok, idx| {
        try table.lookup(tok, &got);
        for (0..128) |k| {
            const exp_u32: u32 = @bitCast(utq.oracle.bf16Round(@floatCast(ref_rows[idx][k])));
            try std.testing.expectEqual(@as(u16, @truncate(exp_u32 >> 16)), got[k]);
        }
    }
    try std.testing.expectError(error.TokenOutOfRange, table.lookup(32, &got));

    // The tower replaces one token in every stream, leaving both adjacent text rows byte-exact.
    const fake = @import("engine_test.zig");
    var backend: fake.B = .{};
    var placed: @import("device_weights.zig").Placed(fake.B) = .{
        .a = gpa,
        .storage = .init(gpa),
        .backend = &backend,
        .reader = &r,
        .c = &c,
    };
    defer placed.storage.deinit();
    const patch = try backend.allocate(256);
    defer backend.release(patch);
    @memset(patch, 0x35);
    const dense = try backend.allocate(32 * 256);
    defer backend.release(dense);
    const dst = try backend.allocate(6 * 256);
    defer backend.release(dst);
    const Patch = struct { src: fake.B.Buffer, src_row: usize, dst_row: usize, count: usize };
    var ops = .{
        .host = gpa,
        .scratch = .{ .backend = &backend },
        .model = .{ .weights = &placed, .embedding = "model.embed_tokens", .c = &c },
        .problem = &p,
        .embed_patches = [_]Patch{.{ .src = patch, .src_row = 0, .dst_row = 1, .count = 1 }},
    };
    const ids = [_]u32{ 0, 7, 31 };
    for (ids) |id| {
        try table.lookup(id, &got);
        @memcpy(dense[id * 256 ..][0..256], std.mem.asBytes(&got));
    }
    for ([_]bool{ false, true }) |compressed| {
        r.utq_embedding = if (compressed) table else null;
        placed.input.buffer = if (compressed) null else dense;
        @memset(dst, 0);
        try @import("gpu_embed.zig").fill(fake.G, &ops, &ids, 128, 2, .{ .buffer = dst, .offset = @as(usize, 0) });
        for (ids, 0..) |id, row| for (0..2) |stream| {
            const want = if (row == 1) patch else dense[id * 256 ..][0..256];
            try std.testing.expectEqualSlices(u8, want, dst[(row * 2 + stream) * 256 ..][0..256]);
        };
    }
    r.namespace = .conditional;
    try std.testing.expectError(error.InvalidEmbedShape, embed.Trellis.open(&r, t));
    r.namespace = .causal;
}
