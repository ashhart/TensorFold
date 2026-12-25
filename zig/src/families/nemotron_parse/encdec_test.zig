//! Parse v1.2/2.0 host contract: config admission, the tensor map against NVIDIA's counts, a float64 forward.
const std = @import("std");
const st = @import("safetensors");
const encdec = @import("encdec.zig");
const image = @import("encdec_image.zig");
const schema = @import("encdec_schema.zig");
const ref = @import("encdec_ref.zig");
const Config = encdec.Config;
const a = std.testing.allocator;

const v1_2 = @embedFile("fixtures/encdec_v1_2_config.json");
const v2_0 = @embedFile("fixtures/encdec_2_0_config.json");
const preprocessor = @embedFile("fixtures/encdec_preprocessor.json");

fn parse(bytes: []const u8) encdec.Error!Config {
    var p: encdec.Problem = .{};
    return encdec.parse(a, bytes, &p);
}

/// `text` with its single `from` replaced; a fixture edit that matches twice or never is a broken test.
fn edit(text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    if (std.mem.count(u8, text, from) != 1) return error.FixtureEditNotUnique;
    return std.mem.replaceOwned(u8, a, text, from, to);
}

fn expectRefused(want: anyerror, text: []const u8, from: []const u8, to: []const u8) !void {
    const changed = try edit(text, from, to);
    defer a.free(changed);
    try std.testing.expectError(want, parse(changed));
}

test "Parse v1.2 and 2.0 configs admit the published graph and ignore the stale mBART names" {
    for ([_][]const u8{ v1_2, v2_0 }, [_]usize{ 52352, 72256 }, [_]bool{ false, true }) |text, vocab, tied| {
        const c = try parse(text);
        try std.testing.expect(c.released and c.tied == tied and c.decoder_start == 2 and c.max_sequence.? == 9000);
        try std.testing.expectEqual(vocab, c.text.vocab); // v1.2's top-level vocab_size 52329 is not the head
        try std.testing.expectEqual(@as(usize, 10), c.text.layers); // not the stored num_hidden_layers 12
        try std.testing.expect(c.text.hidden == 1024 and c.text.heads == 16 and c.text.ffn == 4096 and c.text.eps == 1e-5);
        try std.testing.expect(c.text.pad == 1 and c.text.bos == 0 and c.text.eos == 2);
        const v = c.vision;
        try std.testing.expect(v.hidden == 1280 and v.layers == 32 and v.heads == 16 and v.ffn == 5120 and v.eps == 1e-6);
        try std.testing.expect(v.patch == 16 and v.side == 128 and v.prefix() == 8);
        try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2 }, v.summaryRows());
        for (encdec.markdown_prompt) |id| try std.testing.expect(id < c.text.vocab);
    }
}

test "Parse v1.2/2.0 tensor map holds exactly NVIDIA's published float32 parameter counts" {
    // The model cards' F32 totals less RADIO's six conditioner values; their I64 count of 3 is summary_idxs.
    const v12 = try parse(v1_2);
    const v20 = try parse(v2_0);
    try std.testing.expectEqual(@as(u64, 936275974 - 6), schema.parameters(&v12));
    try std.testing.expectEqual(@as(u64, 903049222 - 6), schema.parameters(&v20));
    try std.testing.expectEqual(schema.requiredTensors(&v20) + 1, schema.requiredTensors(&v12)); // v1.2's own head
    var tower: Tower = .{};
    try schema.each(&v20, &tower);
    try std.testing.expectEqual(@as(u64, 651642886 - 6), tower.values); // C-RADIOv2-H's card
}

const Tower = struct {
    values: u64 = 0,
    pub fn tensor(s: *Tower, name: []const u8, shape: []const usize, need: schema.Need) !void {
        if (need != .required or !std.mem.startsWith(u8, name, schema.vision) or std.mem.startsWith(u8, name, schema.projector)) return;
        var n: u64 = 1;
        for (shape) |x| n *= x;
        s.values += n;
    }
};

test "Parse detection names 3.5, v1.2/2.0, conflicting markers and other models, and 3.5 admission refuses by name" {
    const graphs = [_]struct { []const u8, encdec.Graph }{
        .{ v1_2, .cross_attention },
        .{ v2_0, .cross_attention },
        .{ "{\"model_type\":\"nemotron_parse\",\"legacy_causal_vision_prefix\":true,\"is_encoder_decoder\":true}", .causal_prefix },
        .{ "{\"model_type\":\"nemotron_parse\",\"text_config\":{},\"vision_config\":{}}", .cross_attention },
        .{ "{\"model_type\":\"nemotron_parse\",\"legacy_causal_vision_prefix\":true,\"decoder\":{\"add_cross_attention\":true}}", .conflicting },
        .{ "{\"model_type\":\"mbart\",\"is_encoder_decoder\":true}", .other },
        .{ "not json", .other },
    };
    for (graphs) |g| try std.testing.expectEqual(g[1], try encdec.detectText(a, g[0]));
    try std.testing.expectError(error.NotEncDecConfig, parse("{\"model_type\":\"nemotron_parse\",\"legacy_causal_vision_prefix\":true}"));
    try std.testing.expectError(error.NemotronParseEncDecPending, @import("config.zig").validate(a, v2_0));
}

test "Parse v1.2/2.0 refuses fields that would change the arithmetic or silently take transformers' defaults" {
    const U = error.UnsupportedEncDecConfig;
    const cases = [_]struct { anyerror, []const u8, []const u8 }{
        .{ U, "\"activation_function\": \"gelu\"", "\"activation_function\": \"relu\"" },
        .{ U, "\"scale_embedding\": true", "\"scale_embedding\": false" },
        .{ U, "\"add_final_layer_norm\": true", "\"add_final_layer_norm\": false" },
        .{ U, "\"version\": \"radio_v2.5-h\"", "\"version\": \"radio_v2.5-l\"" },
        .{ U, "\"model\": \"vit_huge_patch16_224\"", "\"model\": \"vit_large_patch16_224\"" },
        .{ U, "\"register_multiple\": 8", "\"register_multiple\": 10" },
        .{ U, "\"cpe_max_size\": 2048", "\"cpe_max_size\": 1024" },
        .{ U, "\"decoder_attention_heads\": 16", "\"decoder_attention_heads\": 15" },
        .{ U, "\"vocab_size\": 72256\n }", "\"vocab_size\": 50000\n }" },
        .{ U, "\"image_size\": [\n  2048", "\"image_size\": [\n  1024" },
        .{ U, "\"NemotronParseForConditionalGeneration\"", "\"VisionEncoderDecoderModel\"" },
        .{ U, "\"patch_size\": 16", "\"patch_size\": 16, \"use_swiglu_ffn\": true" },
        .{ U, "\"patch_size\": 16", "\"patch_size\": 16, \"layerscale_value\": 0.5" },
        .{ U, "\"patch_size\": 16", "\"patch_size\": 16, \"summary_idxs\": [0, 8]" },
        .{ U, "\"patch_size\": 16", "\"patch_size\": 16, \"decoder_hidden_size\": 512" },
        .{ U, "\"is_encoder_decoder\": true,", "\"is_encoder_decoder\": true, \"quantization_config\": {}," },
        .{ U, "\"pad_token_id\": 1,\n \"tie", "\"pad_token_id\": 1, \"text_config\": {},\n \"tie" },
        .{ error.BadEncDecConfig, "\"d_model\": 1024", "\"d_model\": \"1024\"" },
        .{ error.BadEncDecConfig, "\"decoder_ffn_dim\": 4096,", "" },
    };
    for (cases) |case| expectRefused(case[0], v2_0, case[1], case[2]) catch |err| {
        std.debug.print("refusal case {s} -> {s}\n", .{ case[1], case[2] });
        return err;
    };
    try expectRefused(U, v1_2, "\"tie_word_embeddings\": false,\n  \"tokenizer", "\"tie_word_embeddings\": true,\n  \"tokenizer");
}

test "Parse transformers-layout config takes its own names, and the tiny test geometry matches transformers' test" {
    const text =
        \\{"model_type":"nemotron_parse","architectures":["NemotronParseForConditionalGeneration"],
        \\"decoder_start_token_id":2,"is_encoder_decoder":true,"tie_word_embeddings":true,
        \\"vision_config":{"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"patch_size":4,
        \\"max_img_size":32,"num_cls_tokens":4,"num_registers":4,"summary_idxs":[0,1,2],"decoder_hidden_size":32},
        \\"text_config":{"vocab_size":52400,"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,
        \\"intermediate_size":37,"hidden_act":"gelu","pad_token_id":1,"bos_token_id":0,"eos_token_id":2}}
    ;
    const c = try parse(text);
    try std.testing.expect(!c.released and c.vision.ffn == 128 and c.text.ffn == 37 and c.vision.side == 8);
    // test_modeling_nemotron_parse.py: a 16x32 image at patch 4 gives 40 tower rows and 9 cross-attention keys.
    try std.testing.expectEqual(@as(usize, 40), try c.encoderRows(.{ .h = 16, .w = 32 }));
    try std.testing.expectEqual(@as(usize, 9), try c.crossRows(.{ .h = 16, .w = 32 }));
    const page = try parse(v2_0);
    try std.testing.expectEqual(@as(usize, 8 + 128 * 104), try page.encoderRows(encdec.page));
    try std.testing.expectEqual(@as(usize, 128 * 26 + 1), try page.crossRows(encdec.page));
    try std.testing.expectError(error.BadPageGeometry, page.crossRows(.{ .h = 2048, .w = 1660 }));
    try std.testing.expectError(error.BadPageGeometry, page.crossRows(.{ .h = 16, .w = 48 }));
}

test "Parse processor contract admits the published preprocessor and refuses pixel-changing switches" {
    var p: encdec.Problem = .{};
    try image.validate(a, preprocessor, &p);
    const cases = [_][2][]const u8{
        .{ "\"do_rescale\": true", "\"do_rescale\": true, \"do_resize\": true" },
        .{ "\"do_rescale\": true", "\"do_rescale\": true, \"do_pad\": false" },
        .{ "0.00392156862745098", "0.00390625" },
        .{ "0.48145466", "0.48145467" },
        .{ "\"height\": 2048", "\"height\": 1024" },
        .{ "\"final_size\": [\n  2048,\n  1664", "\"final_size\": [\n  1664,\n  2048" },
    };
    for (cases) |case| {
        const changed = try edit(preprocessor, case[0], case[1]);
        defer a.free(changed);
        try std.testing.expectError(error.UnsupportedEncDecConfig, image.validate(a, changed, &p));
    }
}

test "Parse thumbnail and padding follow transformers' float64 arithmetic and centring" {
    // Expected sizes from transformers' NemotronParseImageProcessor.thumbnail evaluated in Python.
    const cases = [_][4]usize{
        .{ 3000, 2000, 2048, 1365 }, .{ 1000, 4000, 416, 1664 }, .{ 100, 100, 100, 100 },     .{ 2049, 1664, 2048, 1663 },
        .{ 4096, 3329, 2048, 1664 }, .{ 7, 5000, 2, 1664 },      .{ 2500, 1700, 2048, 1392 }, .{ 1234, 5678, 361, 1664 },
    };
    for (cases) |c| {
        const got = try image.thumbnail(c[0], c[1], encdec.page);
        try std.testing.expectEqual(encdec.Size{ .h = c[2], .w = c[3] }, got);
    }
    const p = try image.place(101, 99, encdec.page);
    try std.testing.expect(p.top == 973 and p.bottom == 974 and p.left == 782 and p.right == 783);
    try std.testing.expectError(error.ImageTooSmall, image.thumbnail(1, 9000, encdec.page));
}

const Fake = struct {
    arena: std.heap.ArenaAllocator,
    names: st.Header = .empty,
    scales: bool = false,
    fn put(f: *Fake, name: []const u8, shape: []const usize, dtype: st.DType) !void {
        const ar = f.arena.allocator();
        var dims: [st.max_rank]usize = @splat(1);
        @memcpy(dims[0..shape.len], shape);
        try f.names.put(ar, try ar.dupe(u8, name), .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = dims, .begin = 0, .end = 0 });
    }
    pub fn tensor(f: *Fake, name: []const u8, shape: []const usize, need: schema.Need) !void {
        if (need == .required or f.scales) try f.put(name, shape, .f32);
    }
};

test "Parse v1.2/2.0 tensor admission refuses missing, reshaped, mixed-dtype, partial LayerScale and extra tensors" {
    const c = try parse(v2_0);
    var f: Fake = .{ .arena = .init(a) };
    defer f.arena.deinit();
    try schema.each(&c, &f);
    try std.testing.expectEqual(st.DType.f32, try schema.validate(&c, &f.names));
    try f.put("model.encoder.input_conditioner.norm_mean", &.{ 3, 1, 1 }, .f32); // transformers skips these on load
    try f.put("model.encoder.summary_idxs", &.{3}, .i64);
    _ = try schema.validate(&c, &f.names);
    const name = schema.projector ++ "conv2.weight";
    const original = f.names.get(name).?;
    f.names.getPtr(name).?.shape[3] = 2;
    try std.testing.expectError(error.BadParseTensor, schema.validate(&c, &f.names));
    f.names.getPtr(name).?.* = original;
    f.names.getPtr(name).?.dtype = .bf16;
    try std.testing.expectError(error.MixedParseDtype, schema.validate(&c, &f.names));
    f.names.getPtr(name).?.* = original;
    try f.put(schema.head, &.{ c.text.vocab, c.text.hidden }, .f32); // a tied checkpoint has no separate head
    try std.testing.expectError(error.UnexpectedParseTensor, schema.validate(&c, &f.names));
    _ = f.names.swapRemove(schema.head);
    try f.put(schema.layer ++ "0.layer_scale1.lambda1", &.{c.vision.hidden}, .f32);
    try std.testing.expectError(error.MissingParseTensor, schema.validate(&c, &f.names));
    _ = f.names.swapRemove(schema.layer ++ "0.layer_scale1.lambda1");
    _ = f.names.swapRemove(name);
    try std.testing.expectError(error.MissingParseTensor, schema.validate(&c, &f.names));
}

test "Parse reference attention, positions, patches and GELU hold their exact identities" {
    var out: [8]f64 = undefined;
    const q = [_]f64{ 0.5, -2, 1, 3 };
    const k1 = [_]f64{ 7, 1, -1, 2 };
    const v1 = [_]f64{ 0.25, -1.5, 3, 9 };
    try ref.attend(a, out[0..4], &q, &k1, &v1, 1, 1, 2, 2, false); // one key: softmax is exactly 1
    try std.testing.expectEqualSlices(f64, &v1, out[0..4]);
    const k4: [16]f64 = @splat(1);
    const v4 = [_]f64{ 1, 2, 0, 0, 3, 4, 0, 0, 5, 6, 0, 0, 7, 8, 0, 0 };
    try ref.attend(a, out[0..4], &q, &k4, &v4, 1, 4, 2, 2, false); // equal scores: the exact mean
    try std.testing.expectEqualSlices(f64, &.{ 4, 5, 0, 0 }, out[0..4]);
    const table = [_]f64{ 0, 4, 8, 12 }; // a 2x2 table of one channel
    var grid: [16]f64 = undefined;
    ref.positions(&grid, &table, 2, 1, 4, 4);
    try std.testing.expectEqualSlices(f64, &.{ 0, 1, 3, 4, 2, 3, 5, 6, 6, 7, 9, 10, 8, 9, 11, 12 }, &grid);
    var same: [4]f64 = undefined;
    ref.positions(&same, &table, 2, 1, 2, 2); // the page's own size: the table unchanged
    try std.testing.expectEqualSlices(f64, &table, &same);
    var crop: [2]f64 = undefined;
    ref.positions(&crop, &table, 2, 1, 1, 2); // a shorter grid crops rows, it does not resize
    try std.testing.expectEqualSlices(f64, &.{ 0, 4 }, &crop);
    var pixels: [3 * 2 * 4]f64 = undefined;
    for (&pixels, 0..) |*px, i| px.* = @floatFromInt(i);
    var flat: [24]f64 = undefined;
    ref.patchify(&flat, &pixels, 2, 4, 2);
    try std.testing.expectEqualSlices(f64, &.{ 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21 }, flat[0..12]);
    try std.testing.expectEqual(@as(f64, 0), ref.gelu(0));
    try std.testing.expectApproxEqAbs(@as(f64, 0.8413447460685429), ref.gelu(1), 1e-15);
}

/// The tiny graph the independent Python pass runs: transformers' test sizes at width 8.
fn tiny(tied: bool) Config {
    return .{
        .vision = .{ .hidden = 8, .layers = 2, .heads = 2, .ffn = 32, .patch = 4, .side = 8, .cls = 4, .registers = 4, .summary = .{ 0, 1, 2, 0, 0, 0, 0, 0 }, .summary_len = 3, .eps = 1e-6 },
        .text = .{ .hidden = 8, .layers = 2, .heads = 2, .ffn = 16, .vocab = 24, .pad = 1, .bos = 0, .eos = 2 },
        .tied = tied,
        .decoder_start = 2,
        .max_sequence = null,
        .released = false,
    };
}

/// Dyadic values from FNV-1a of the name and SplitMix64 of the index, exact in float32; norm weights near 1.
fn values(out: []f64, name: []const u8, scale: f64) void {
    var h: u64 = 14695981039346656037;
    for (name) |ch| h = (h ^ ch) *% 1099511628211;
    for (out, 0..) |*v, i| {
        var z = h +% @as(u64, i) *% 0x9E3779B97F4A7C15 +% 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        z ^= z >> 31;
        v.* = (@as(f64, @floatFromInt(z >> 40)) - 0x1p23) / 0x1p25 * scale;
    }
    const is_norm = std.mem.indexOf(u8, name, "norm") != null and std.mem.endsWith(u8, name, ".weight");
    if (is_norm) for (out) |*v| {
        v.* += 1;
    };
}

const Synthetic = struct {
    w: ref.Weights,
    arena: std.heap.ArenaAllocator,
    scales: bool = false,
    head_from_embedding: bool = false,
    fn init(scales: bool) Synthetic {
        return .{ .w = .{ .a = a }, .arena = .init(a), .scales = scales };
    }
    fn deinit(s: *Synthetic) void {
        s.w.deinit();
        s.arena.deinit();
    }
    pub fn tensor(s: *Synthetic, name: []const u8, shape: []const usize, need: schema.Need) !void {
        if (need == .layer_scale and !s.scales) return;
        var n: usize = 1;
        for (shape) |x| n *= x;
        const ar = s.arena.allocator();
        const data = try ar.alloc(f64, n);
        if (need == .layer_scale) @memset(data, 1) else values(data, if (s.head_from_embedding and std.mem.eql(u8, name, schema.head)) schema.decoder ++ "embed_tokens.weight" else name, 1);
        try s.w.map.put(a, try ar.dupe(u8, name), data);
    }
};

const ids = [_]u32{ 2, 0, 5, 7, 11, 3 };
const size: encdec.Size = .{ .h = 16, .w = 32 };

fn run(c: *const Config, s: *Synthetic) ![]f64 {
    var pixels: [3 * 16 * 32]f64 = undefined;
    values(&pixels, "pixels", 8);
    return ref.forward(a, c, &s.w, &pixels, size, &ids);
}

// From an independent float64 pass of modeling_nemotron_parse.py in plain Python; libm exp and erf differ.
const golden_first_row = [_]f64{
    -0.3228872331163395,
    0.5481266324320557,
    0.8660969842369243,
    -0.1794108311228686,
    0.6923635677323379,
    0.16754755949028494,
    -0.7000385991686594,
    -0.327581808531329,
    0.08295396885005803,
    0.71801996247808,
    0.4319867440301758,
    0.2352429745776902,
    -0.0034169301845393824,
    0.9970647534597229,
    -0.45728326825279425,
    -0.5507616444373444,
    -0.40118502967499675,
    -0.24780715853240498,
    -0.4015006900546151,
    -0.3476934789305745,
    -0.5755940145835328,
    -0.8851749599498376,
    0.23712516877549217,
    0.2515645968277576,
};
const golden_last_row = [_]f64{
    0.011676358897266037,
    -0.4236955177194643,
    -0.011181933282792062,
    1.1673080993859462,
    -0.09105723242936117,
    -0.13862085416666814,
    -0.38686471912364473,
    0.771564571303732,
    0.07813271460999625,
    -0.23109184973695476,
    -0.5144615486028804,
    0.3964287853820543,
    0.2213944149468265,
    -0.024934875587491023,
    0.09089579055156258,
    0.5782587842916265,
    -0.3154453522034508,
    0.08771273652767783,
    0.2544476090678765,
    -0.13975887107758092,
    0.07827774522984969,
    -0.3259353152971412,
    0.02673395055779746,
    -0.2773177085687573,
};

test "Parse float64 forward reads the whole tensor map, is deterministic and causal, and agrees with an independent pass" {
    const c = tiny(true);
    var s = Synthetic.init(false);
    defer s.deinit();
    try schema.each(&c, &s);
    const logits = try run(&c, &s);
    defer a.free(logits);
    try std.testing.expectEqual(schema.requiredTensors(&c), s.w.read.count());
    const v = c.text.vocab;
    for (golden_first_row, logits[0..golden_first_row.len]) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-12);
    for (golden_last_row, logits[(ids.len - 1) * v ..][0..golden_last_row.len]) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-12);
    const again = try run(&c, &s);
    defer a.free(again);
    try std.testing.expectEqualSlices(f64, logits, again);
    var pixels: [3 * 16 * 32]f64 = undefined;
    values(&pixels, "pixels", 8);
    const short = try ref.forward(a, &c, &s.w, &pixels, size, ids[0..3]); // later rows never reach earlier ones
    defer a.free(short);
    try std.testing.expectEqualSlices(f64, logits[0 .. 3 * v], short);
}

test "Parse float64 forward: an untied copy of the embedding and identity LayerScale rows change no bit" {
    const tied = tiny(true);
    var base = Synthetic.init(false);
    defer base.deinit();
    try schema.each(&tied, &base);
    const want = try run(&tied, &base);
    defer a.free(want);
    const untied = tiny(false);
    var copy = Synthetic.init(true);
    defer copy.deinit();
    copy.head_from_embedding = true;
    try schema.each(&untied, &copy);
    const got = try run(&untied, &copy);
    defer a.free(got);
    try std.testing.expectEqualSlices(f64, want, got);
    try std.testing.expectEqual(schema.requiredTensors(&untied) + 2 * untied.vision.layers, copy.w.read.count());
}
