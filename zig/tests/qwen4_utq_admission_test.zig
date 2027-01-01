//! Unit tests for Qwen4 `utq.v1` CPU admission, role/shape checks, competing markers, and budgets.

const std = @import("std");
const core = @import("core");
const utq = core.utq;
const q4 = @import("qwen4_utq_plan");

fn writeSyntheticShard(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    rel: []const u8,
    header_json: []const u8,
    payload_len: usize,
) ![64]u8 {
    var out = try gpa.alloc(u8, 8 + header_json.len + payload_len);
    defer gpa.free(out);
    std.mem.writeInt(u64, out[0..8], header_json.len, .little);
    @memcpy(out[8..][0..header_json.len], header_json);
    @memset(out[8 + header_json.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = rel, .data = out });
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(out, &d, .{});
    return std.fmt.bytesToHex(d, .lower);
}

const SyntheticOpts = struct {
    embed_mode: enum { trellis, bf16, both } = .trellis,
    embed_bpw_x2: u8 = 6,
    embed_cb: utq.CodebookId = .gauss128_i8,
    up_bpw_x2: u8 = 6,
    up_cb: utq.CodebookId = .gauss128_i8,
    inter: usize = 128,
    transpose_down: bool = true,
    include_vision: bool = false,
};

fn buildSyntheticQwen4Dir(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, opts: SyntheticOpts) !void {
    // Shape: hidden=128, intermediate=opts.inter (64 or 128), experts=2, vocab=32.
    const hidden: usize = 128;
    const inter: usize = opts.inter;
    const experts: usize = 2;
    const vocab: usize = 32;
    const nw_g = utq.format.tileWords(6);
    const nw_u = utq.format.tileWords(opts.up_bpw_x2);
    const nw_e = utq.format.tileWords(opts.embed_bpw_x2);

    // UTQ shard holds MoE gate/up/down, lm_head, and optional embed_tokens.
    const gu_rt = inter / 32;
    const gu_cb = hidden / 8;
    const d_rt = if (opts.transpose_down) hidden / 32 else inter / 32;
    const d_cb = if (opts.transpose_down) inter / 8 else hidden / 8;

    const g_wbytes = experts * gu_rt * gu_cb * nw_g * 4;
    const g_sbytes = experts * inter * 4;
    const g_sgbytes = (hidden / 32) * 4;
    const u_wbytes = experts * gu_rt * gu_cb * nw_u * 4;
    const u_sbytes = experts * inter * 4;
    const d_wbytes = experts * d_rt * d_cb * nw_g * 4;
    const d_sbytes = experts * (d_rt * 32) * 4;
    const d_sgbytes = ((d_cb * 8) / 32) * 4;
    const lm_wbytes = 1 * gu_cb * nw_g * 4;
    const e_wbytes = 1 * gu_cb * nw_e * 4;
    const lm_sbytes = vocab * 4;
    const lm_sgbytes = (hidden / 32) * 4;

    var off: usize = 0;
    const g_w0 = off;
    off += g_wbytes;
    const g_s0 = off;
    off += g_sbytes;
    const g_sg0 = off;
    off += g_sgbytes;
    const u_w0 = off;
    off += u_wbytes;
    const u_s0 = off;
    off += u_sbytes;
    const d_w0 = off;
    off += d_wbytes;
    const d_s0 = off;
    off += d_sbytes;
    const d_sg0 = off;
    off += d_sgbytes;
    const lm_w0 = off;
    off += lm_wbytes;
    const lm_s0 = off;
    off += lm_sbytes;
    const lm_sg0 = off;
    off += lm_sgbytes;

    const has_t_embed = opts.embed_mode == .trellis or opts.embed_mode == .both;
    const e_w0 = off;
    if (has_t_embed) off += e_wbytes;
    const e_s0 = off;
    if (has_t_embed) off += lm_sbytes;
    const e_sg0 = off;
    if (has_t_embed) off += lm_sgbytes;

    const pfx = "model.language_model";
    const embed_hdr = if (has_t_embed) try std.fmt.allocPrint(
        gpa,
        ",\"{s}.embed_tokens.trellis\":{{\"dtype\":\"U32\",\"shape\":[1,{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.embed_tokens.scales\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.embed_tokens.signs\":{{\"dtype\":\"U32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}",
        .{ pfx, gu_cb, nw_e, e_w0, e_w0 + e_wbytes, pfx, vocab, e_s0, e_s0 + lm_sbytes, pfx, hidden / 32, e_sg0, e_sg0 + lm_sgbytes },
    ) else try gpa.dupe(u8, "");
    defer gpa.free(embed_hdr);

    const embed_prec = if (has_t_embed) try std.fmt.allocPrint(gpa, ",\\\"model.language_model.embed_tokens\\\":{d}", .{opts.embed_bpw_x2}) else try gpa.dupe(u8, "");
    defer gpa.free(embed_prec);
    const embed_cb = if (has_t_embed) try std.fmt.allocPrint(gpa, ",\\\"model.language_model.embed_tokens\\\":{d}", .{@backingInt(opts.embed_cb)}) else try gpa.dupe(u8, "");
    defer gpa.free(embed_cb);
    const need_high = opts.up_bpw_x2 >= 13 or (has_t_embed and opts.embed_bpw_x2 >= 13);
    const need_r1 = opts.up_bpw_x2 == 2 or (has_t_embed and opts.embed_bpw_x2 == 2);
    const req_shard = if (need_high and need_r1) "[\\\"lsb_ring\\\",\\\"embedding\\\",\\\"rate_1p0\\\",\\\"rate_high\\\"]" else if (need_high) "[\\\"lsb_ring\\\",\\\"embedding\\\",\\\"rate_high\\\"]" else if (need_r1) "[\\\"lsb_ring\\\",\\\"embedding\\\",\\\"rate_1p0\\\"]" else "[\\\"lsb_ring\\\",\\\"embedding\\\"]";
    const req_cfg = if (need_high and need_r1) "[\"lsb_ring\",\"embedding\",\"rate_1p0\",\"rate_high\"]" else if (need_high) "[\"lsb_ring\",\"embedding\",\"rate_high\"]" else if (need_r1) "[\"lsb_ring\",\"embedding\",\"rate_1p0\"]" else "[\"lsb_ring\",\"embedding\"]";
    const meta_hdr = try std.fmt.allocPrint(
        gpa,
        "{{\"__metadata__\":{{" ++
            "\"schema_version\":\"utq.v1\",\"format\":\"utq.v1\",\"format_version\":\"1\",\"min_reader_version\":\"1\"," ++
            "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":\"128\"," ++
            "\"rot_out\":\"false\",\"tail_bite\":\"true\",\"signs_dtype\":\"packed_1bit_u32\",\"required_features_json\":\"{s}\"," ++
            "\"precision_map_json\":\"{{\\\"{s}.layers.0.mlp.experts.gate_proj\\\":6,\\\"{s}.layers.0.mlp.experts.up_proj\\\":{d},\\\"{s}.layers.0.mlp.experts.down_proj\\\":6,\\\"lm_head\\\":6{s}}}\"," ++
            "\"codebook_map_json\":\"{{\\\"{s}.layers.0.mlp.experts.gate_proj\\\":0,\\\"{s}.layers.0.mlp.experts.up_proj\\\":{d},\\\"{s}.layers.0.mlp.experts.down_proj\\\":0,\\\"lm_head\\\":0{s}}}\"," ++
            "\"signs_alias_json\":\"{{\\\"{s}.layers.0.mlp.experts.up_proj\\\":\\\"{s}.layers.0.mlp.experts.gate_proj.signs\\\"}}\"}},",
        .{ req_shard, pfx, pfx, opts.up_bpw_x2, pfx, embed_prec, pfx, pfx, @backingInt(opts.up_cb), pfx, embed_cb, pfx, pfx },
    );
    defer gpa.free(meta_hdr);
    const moe_hdr = try std.fmt.allocPrint(
        gpa,
        "\"{s}.layers.0.mlp.experts.gate_proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[{d},{d},{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.layers.0.mlp.experts.gate_proj.scales\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.layers.0.mlp.experts.gate_proj.signs\":{{\"dtype\":\"U32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.layers.0.mlp.experts.up_proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[{d},{d},{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.layers.0.mlp.experts.up_proj.scales\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}},",
        .{
            pfx,   experts,           gu_rt, gu_cb,   nw_g,            g_w0,  g_w0 + g_wbytes,
            pfx,   experts,           inter, g_s0,    g_s0 + g_sbytes, pfx,   hidden / 32,
            g_sg0, g_sg0 + g_sgbytes, pfx,   experts, gu_rt,           gu_cb, nw_u,
            u_w0,  u_w0 + u_wbytes,   pfx,   experts, inter,           u_s0,  u_s0 + u_sbytes,
        },
    );
    defer gpa.free(moe_hdr);
    const tail_hdr = try std.fmt.allocPrint(
        gpa,
        "\"{s}.layers.0.mlp.experts.down_proj.trellis\":{{\"dtype\":\"U32\",\"shape\":[{d},{d},{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.layers.0.mlp.experts.down_proj.scales\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"{s}.layers.0.mlp.experts.down_proj.signs\":{{\"dtype\":\"U32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"lm_head.trellis\":{{\"dtype\":\"U32\",\"shape\":[1,{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"lm_head.scales\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"lm_head.signs\":{{\"dtype\":\"U32\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}{s}}}",
        .{
            pfx,   experts,           d_rt,        d_cb,   nw_g,                d_w0,              d_w0 + d_wbytes,
            pfx,   experts,           d_rt * 32,   d_s0,   d_s0 + d_sbytes,     pfx,               (d_cb * 8) / 32,
            d_sg0, d_sg0 + d_sgbytes, gu_cb,       nw_g,   lm_w0,               lm_w0 + lm_wbytes, vocab,
            lm_s0, lm_s0 + lm_sbytes, hidden / 32, lm_sg0, lm_sg0 + lm_sgbytes, embed_hdr,
        },
    );
    defer gpa.free(tail_hdr);
    const utq_hdr = try std.mem.concat(gpa, u8, &.{ meta_hdr, moe_hdr, tail_hdr });
    defer gpa.free(utq_hdr);
    const utq_sha = try writeSyntheticShard(gpa, io, dir, "model-utq.safetensors", utq_hdr, off);

    // Passthrough shard: BF16 router [2, 128], shared_expert_gate [1, 128], optional embed_tokens and vision weight.
    const r_bytes = experts * hidden * 2;
    const sg_bytes = hidden * 2;
    const e_pt_bytes = vocab * hidden * 2;
    const vis_bytes: usize = 4096;
    const has_pt_embed = opts.embed_mode == .bf16 or opts.embed_mode == .both;
    const vis_off = r_bytes + sg_bytes + if (has_pt_embed) e_pt_bytes else 0;
    const pt_total = vis_off + if (opts.include_vision) vis_bytes else 0;
    const pt_embed = if (has_pt_embed) try std.fmt.allocPrint(
        gpa,
        ",\"{s}.embed_tokens.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
        .{ pfx, vocab, hidden, r_bytes + sg_bytes, r_bytes + sg_bytes + e_pt_bytes },
    ) else try gpa.dupe(u8, "");
    defer gpa.free(pt_embed);
    const pt_vis = if (opts.include_vision) try std.fmt.allocPrint(
        gpa,
        ",\"model.visual.patch_embed.weight\":{{\"dtype\":\"BF16\",\"shape\":[16,128],\"data_offsets\":[{d},{d}]}}",
        .{ vis_off, vis_off + vis_bytes },
    ) else try gpa.dupe(u8, "");
    defer gpa.free(pt_vis);

    const pt_hdr = try std.fmt.allocPrint(
        gpa,
        "{{\"__metadata__\":{{\"format\":\"pt\"}}," ++
            "\"{s}.layers.0.mlp.gate.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"{s}.layers.0.mlp.shared_expert_gate.weight\":{{\"dtype\":\"BF16\",\"shape\":[1,{d}],\"data_offsets\":[{d},{d}]}}{s}{s}}}",
        .{ pfx, experts, hidden, r_bytes, pfx, hidden, r_bytes, r_bytes + sg_bytes, pt_embed, pt_vis },
    );
    defer gpa.free(pt_hdr);
    const pt_sha = try writeSyntheticShard(gpa, io, dir, "model-pt.safetensors", pt_hdr, pt_total);

    const embed_cfg = if (has_t_embed) try std.fmt.allocPrint(
        gpa,
        ",\"{s}.embed_tokens\":{{\"kind\":\"embedding\",\"bpw_x2\":{d},\"codebook_id\":{d},\"shape\":[{d},{d}],\"shard\":\"model-utq.safetensors\"}}",
        .{ pfx, opts.embed_bpw_x2, @backingInt(opts.embed_cb), vocab, hidden },
    ) else try gpa.dupe(u8, "");
    defer gpa.free(embed_cfg);

    const prov = "\"base_revision\":\"sha256:0123456789abcdef\",\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";
    const cfg = try std.fmt.allocPrint(
        gpa,
        "{{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
            "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false," ++
            "\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\",\"packaging_mode\":\"complete\",{s}" ++
            "\"required_features\":{s}," ++
            "\"passthrough_shards\":[\"model-pt.safetensors\"]," ++
            "\"shard_sha256\":{{\"model-utq.safetensors\":\"{s}\",\"model-pt.safetensors\":\"{s}\"}}," ++
            "\"tensors\":{{" ++
            "\"{s}.layers.0.mlp.experts.gate_proj\":{{\"kind\":\"moe\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[{d},{d},{d}],\"shard\":\"model-utq.safetensors\"}}," ++
            "\"{s}.layers.0.mlp.experts.up_proj\":{{\"kind\":\"moe\",\"bpw_x2\":{d},\"codebook_id\":{d},\"shape\":[{d},{d},{d}],\"shard\":\"model-utq.safetensors\",\"signs_alias\":\"{s}.layers.0.mlp.experts.gate_proj.signs\"}}," ++
            "\"{s}.layers.0.mlp.experts.down_proj\":{{\"kind\":\"moe\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[{d},{d},{d}],\"shard\":\"model-utq.safetensors\"}}," ++
            "\"lm_head\":{{\"kind\":\"dense\",\"bpw_x2\":6,\"codebook_id\":0,\"shape\":[{d},{d}],\"shard\":\"model-utq.safetensors\"}}{s}" ++
            "}}}}",
        .{
            prov,    req_cfg,        utq_sha,                 pt_sha,  pfx,    experts,   inter, hidden,
            pfx,     opts.up_bpw_x2, @backingInt(opts.up_cb), experts, inter,  hidden,    pfx,   pfx,
            experts, d_rt * 32,      d_cb * 8,                vocab,   hidden, embed_cfg,
        },
    );
    defer gpa.free(cfg);
    try dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = cfg });
}

test "qwen4 admission: validates exact roles, PLE embed budget, stream scaling, and refuses bogus shapes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Valid synthetic Qwen4 with UTQ trellis embed + PLE materialized budget + stream KV scaling.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .trellis });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();

        const s1: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 128, .experts = 2, .top_k = 1, .vocab = 32, .ple_count = 4, .streams = 1, .context = 256 };
        var a1 = try q4.admitQwen4(gpa, io, dir, &cp, s1, 4);
        defer a1.deinit(gpa);
        try std.testing.expectEqual(q4.EmbedSource.utq_trellis, a1.embed_source);
        try std.testing.expect(a1.lm_head_is_trellis);
        try std.testing.expectEqual(@as(usize, 1), a1.moe_roles.len);
        try std.testing.expect(a1.moe_roles[0].has_shared_gate);
        try std.testing.expect(a1.moe_roles[0].gate_up_signs_shared);
        try std.testing.expectEqual(@as(u64, 0), a1.embed_materialized_bytes);
        try std.testing.expectEqual(try cp.getTrellis("embed_tokens").?.uniquePackedBytes(), a1.host_mapped_bytes);

        const s4: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 128, .experts = 2, .top_k = 1, .vocab = 32, .ple_count = 0, .streams = 4, .context = 256 };
        var a4 = try q4.admitQwen4(gpa, io, dir, &cp, s4, 4);
        defer a4.deinit(gpa);
        try std.testing.expectEqual(@as(u64, 0), a4.embed_materialized_bytes);
        try std.testing.expectEqual(a1.kv_state_bytes * 4, a4.kv_state_bytes);

        const gate = cp.trellis.getPtr("layers.0.mlp.experts.gate_proj").?;
        const up = cp.trellis.getPtr("layers.0.mlp.experts.up_proj").?;
        gate.rate = .{ .per_expert = .{ .bpw_x2 = &.{ 7, 10 }, .codebook = &.{ .gauss128_i8, .gauss1024_i8 }, .pair_mask = 0x1010, .word_offsets = &.{ 0, 1792 } } };
        up.rate = gate.rate;
        var mixed = try q4.admitQwen4(gpa, io, dir, &cp, s1, 1);
        defer mixed.deinit(gpa);
        try std.testing.expect(mixed.moe_roles[0].down_rate == .uniform);
        up.rate.per_expert.bpw_x2 = &.{ 10, 7 };
        up.rate.per_expert.codebook = &.{ .gauss1024_i8, .gauss128_i8 };
        var untied_pe = try q4.admitQwen4(gpa, io, dir, &cp, s1, 1);
        defer untied_pe.deinit(gpa);
        try std.testing.expect(!untied_pe.moe_roles[0].gate_rate.eql(untied_pe.moe_roles[0].up_rate));
        up.rate = gate.rate;

        // Bogus shapes must fail closed.
        var bad_inter = s1;
        bad_inter.intermediate = 999999;
        try std.testing.expectError(error.InvalidMoeShape, q4.admitQwen4(gpa, io, dir, &cp, bad_inter, 1));

        var bad_topk = s1;
        bad_topk.top_k = 50;
        try std.testing.expectError(error.InvalidModelShape, q4.admitQwen4(gpa, io, dir, &cp, bad_topk, 1));

        var bad_vocab = s1;
        bad_vocab.vocab = 7;
        try std.testing.expectError(error.InvalidEmbedShape, q4.admitQwen4(gpa, io, dir, &cp, bad_vocab, 1));

        // Padded text trellis (orig_n < nPad()) fails closed at admission before GPU load.
        const head = cp.trellis.getPtr("lm_head").?;
        const orig_n_saved = head.orig_n;
        head.orig_n = 30;
        var pad_s = s1;
        pad_s.vocab = 30;
        const emb = cp.trellis.getPtr("embed_tokens").?;
        const emb_n_saved = emb.orig_n;
        emb.orig_n = 30;
        try std.testing.expectError(error.PaddedShapeUnsupported, q4.admitQwen4(gpa, io, dir, &cp, pad_s, 1));
        head.orig_n = orig_n_saved;
        emb.orig_n = emb_n_saved;

        // Non-dense lm_head kind must fail closed.
        head.kind = .embedding;
        try std.testing.expectError(error.InvalidLmHeadShape, q4.admitQwen4(gpa, io, dir, &cp, s1, 1));
        head.kind = .dense;

        // Real TensorFold competing markers (exact + suffix scan) must be refused without fallback.
        for ([_][]const u8{ "model.fitq", "drafter.fitq", "moe_L07.tffp5", "layer_12.tffpw", "manifests/exlr8-manifest-home.json" }) |marker| {
            if (std.mem.indexOfScalar(u8, marker, '/')) |slash| try tmp.dir.createDirPath(io, marker[0..slash]);
            try tmp.dir.writeFile(io, .{ .sub_path = marker, .data = "marker" });
            try std.testing.expectError(error.CompetingQuantFormat, q4.admitQwen4(gpa, io, dir, &cp, s1, 1));
            try tmp.dir.deleteFile(io, marker);
        }
    }

    // 2. BF16 passthrough embed_tokens accepted.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .bf16 });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();
        const s: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 128, .experts = 2, .top_k = 1, .vocab = 32, .ple_count = 4, .streams = 1, .context = 256 };
        var adm = try q4.admitQwen4(gpa, io, dir, &cp, s, 1);
        defer adm.deinit(gpa);
        try std.testing.expectEqual(q4.EmbedSource.bf16_passthrough, adm.embed_source);
        try std.testing.expectEqual(cp.getPassthrough("embed_tokens").?.bytes, adm.host_mapped_bytes);
        // FP8 PLE has two separately mapped passthroughs per layer.
        const table = "layers.0.ple.ple_embedding.ngram_embedding.shard_0";
        var entry = cp.getPassthrough("embed_tokens").?;
        const table_bytes = entry.bytes;
        try cp.passthrough.put(cp.arena.allocator(), table, entry);
        entry.bytes = 128;
        try cp.passthrough.put(cp.arena.allocator(), table ++ ".weight_scale", entry);
        var mapped = try q4.admitQwen4(gpa, io, dir, &cp, s, 1);
        defer mapped.deinit(gpa);
        try std.testing.expectEqual(adm.weight_bytes, mapped.weight_bytes);
        try std.testing.expectEqual(adm.host_mapped_bytes + table_bytes + 128, mapped.host_mapped_bytes);
        try std.testing.expectEqual(@as(u64, 0), adm.embed_materialized_bytes);
    }

    // 3. Ambiguous multiple embed_tokens representations refused.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .both });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();
        const s: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 128, .experts = 2, .top_k = 1, .vocab = 32, .streams = 1, .context = 256 };
        try std.testing.expectError(error.AmbiguousEmbedTokens, q4.admitQwen4(gpa, io, dir, &cp, s, 1));
    }

    // 4. Independent gate/up rates are admitted and tracked separately on MoeLayerRole.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .trellis, .up_bpw_x2 = 5 });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();
        const s: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 128, .experts = 2, .top_k = 1, .vocab = 32, .ple_count = 0, .streams = 1, .context = 256 };
        var adm = try q4.admitQwen4(gpa, io, dir, &cp, s, 1);
        defer adm.deinit(gpa);
        try std.testing.expectEqual(@as(u8, 6), adm.moe_roles[0].gate_rate.uniform.bpw_x2);
        try std.testing.expectEqual(@as(u8, 5), adm.moe_roles[0].up_rate.uniform.bpw_x2);
    }
    // 5. Positive hidden != intermediate (128 vs 256) + vision tensor excluded from GPU weight budget.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .trellis, .inter = 256, .transpose_down = true, .include_vision = true });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();
        const s: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 256, .experts = 2, .top_k = 1, .vocab = 32, .ple_count = 0, .streams = 1, .context = 256 };
        var adm = try q4.admitQwen4(gpa, io, dir, &cp, s, 1);
        defer adm.deinit(gpa);
        try std.testing.expectEqual(@as(u64, 4096), adm.excluded_non_text_bytes);
        try std.testing.expectEqual(try cp.getTrellis("embed_tokens").?.uniquePackedBytes(), adm.host_mapped_bytes);
        try std.testing.expectEqual(cp.budget.total_bytes - 4096, adm.weight_bytes + adm.host_mapped_bytes);
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .trellis, .inter = 64, .transpose_down = false });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(dir);
        var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
        defer cp.deinit();
        const s: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 64, .experts = 2, .top_k = 1, .vocab = 32, .streams = 1, .context = 256 };
        try std.testing.expectError(error.InvalidMoeShape, q4.admitQwen4(gpa, io, dir, &cp, s, 1));
    }

    // 6. Extended 0.3.0 rates allowed on host-decoded embed_tokens, rejected on GPU-resident MoE before allocation.
    for ([_]struct { bpw: u8, cb: utq.CodebookId }{
        .{ .bpw = 2, .cb = .gauss128_i8 },
        .{ .bpw = 13, .cb = .gauss512_i8 },
    }) |tc| {
        {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .trellis, .embed_bpw_x2 = tc.bpw, .embed_cb = tc.cb });
            const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
            defer gpa.free(dir);
            var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
            defer cp.deinit();
            const s: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 128, .experts = 2, .top_k = 1, .vocab = 32, .streams = 1, .context = 256 };
            var adm = try q4.admitQwen4(gpa, io, dir, &cp, s, 1);
            defer adm.deinit(gpa);
            try std.testing.expectEqual(q4.EmbedSource.utq_trellis, adm.embed_source);
        }
        {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try buildSyntheticQwen4Dir(gpa, io, tmp.dir, .{ .embed_mode = .trellis, .up_bpw_x2 = tc.bpw, .up_cb = tc.cb });
            const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
            defer gpa.free(dir);
            var cp = try utq.plan.buildCheckpointPlan(gpa, io, dir, .{ .strict_utq = false });
            defer cp.deinit();
            const s: q4.ModelShape = .{ .layers = 1, .hidden = 128, .intermediate = 128, .experts = 2, .top_k = 1, .vocab = 32, .streams = 1, .context = 256 };
            try std.testing.expectError(error.UnsupportedGpuRate, q4.admitQwen4(gpa, io, dir, &cp, s, 1));
        }
    }
}
