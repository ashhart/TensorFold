//! Host config/refusal and live Metal GPU parity tests for Amazon-FMR/Ergo-dspark.
const std = @import("std");
const ergo = @import("ergo.zig");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const dspark_mod = @import("ergo_dspark.zig");
const samp_mod = @import("sampler.zig");
const ergo_model_test = @import("ergo_model_test.zig");

const f32ToBf16 = ergo.f32ToBf16;

const StEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: [2]usize,
    rank: u8,
    bytes: []const u8,
};

fn writeSafetensors(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, entries: []const StEntry) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var off: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try hdr.append(a, ',');
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.shape[0..e.rank], 0..) |d, j| {
            if (j > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + e.bytes.len });
        off += e.bytes.len;
    }
    try hdr.append(a, '}');

    const total = 8 + hdr.items.len + off;
    const out = try a.alloc(u8, total);
    defer a.free(out);
    std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var cur: usize = 8 + hdr.items.len;
    for (entries) |e| {
        @memcpy(out[cur .. cur + e.bytes.len], e.bytes);
        cur += e.bytes.len;
    }
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = out });
}

const MarkovTransition = struct {
    prev: u32,
    next: u32,
};

fn buildSyntheticDsparkDir(a: std.mem.Allocator, io: std.Io, parent: std.Io.Dir, sub_dir: []const u8) !void {
    return buildSyntheticDsparkDirWithTransitions(a, io, parent, sub_dir, &.{});
}

fn buildSyntheticDsparkDirWithTransitions(
    a: std.mem.Allocator,
    io: std.Io,
    parent: std.Io.Dir,
    sub_dir: []const u8,
    transitions: []const MarkovTransition,
) !void {
    const H: usize = 128;
    const I: usize = 256;
    const L: usize = 2;
    const n_heads: usize = 2;
    const n_kv: usize = 1;
    const hd: usize = 128;
    const Q: usize = n_heads * hd;
    const KV: usize = n_kv * hd;
    const V: usize = 256;
    const mr: usize = 16;

    try parent.createDirPath(io, sub_dir);
    var dir = try parent.openDir(io, sub_dir, .{});
    defer dir.close(io);

    try dir.writeFile(io, .{
        .sub_path = "config.json",
        .data =
        \\{
        \\  "architectures": ["DSparkDraftModel"],
        \\  "block_size": 8,
        \\  "confidence_head_with_markov": true,
        \\  "dflash_config": {
        \\    "confidence_head_with_markov": true,
        \\    "enable_confidence_head": true,
        \\    "markov_rank": 16,
        \\    "mask_token_id": 4,
        \\    "target_layer_ids": [0, 1, 2, 3]
        \\  },
        \\  "enable_confidence_head": true,
        \\  "head_dim": 128,
        \\  "hidden_size": 128,
        \\  "intermediate_size": 256,
        \\  "markov_rank": 16,
        \\  "num_attention_heads": 2,
        \\  "num_hidden_layers": 2,
        \\  "num_key_value_heads": 1,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000.0,
        \\  "sliding_window": 32,
        \\  "vocab_size": 256
        \\}
        ,
    });

    var prng = std.Random.DefaultPrng.init(0xD59A4C01);
    const rand = prng.random();

    var owned_u8: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_u8.items) |b| a.free(b);
        owned_u8.deinit(a);
    }
    var owned_str: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_str.items) |s| a.free(s);
        owned_str.deinit(a);
    }
    var entries: std.ArrayList(StEntry) = .empty;
    defer entries.deinit(a);

    const pushBf16 = struct {
        fn call(al: std.mem.Allocator, r: std.Random, list: *std.ArrayList(StEntry), bufs: *std.ArrayList([]u8), name: []const u8, shape: []const usize, scale: f32, constant_val: ?f32) !void {
            var n: usize = 1;
            var sh = [2]usize{ 0, 0 };
            for (shape, 0..) |d, idx| {
                n *= d;
                sh[idx] = d;
            }
            const raw = try al.alloc(u8, n * 2);
            try bufs.append(al, raw);
            const vals: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            for (vals) |*v| {
                const fv = constant_val orelse ((r.float(f32) * 2.0 - 1.0) * scale);
                v.* = f32ToBf16(fv);
            }
            try list.append(al, .{ .name = name, .dtype = "BF16", .shape = sh, .rank = @intCast(shape.len), .bytes = raw });
        }
    }.call;

    const nm = struct {
        fn f(al: std.mem.Allocator, strs: *std.ArrayList([]u8), comptime fmt: []const u8, args: anytype) ![]const u8 {
            const s = try std.fmt.allocPrint(al, fmt, args);
            try strs.append(al, s);
            return s;
        }
    }.f;

    try pushBf16(a, rand, &entries, &owned_u8, "fc.weight", &.{ H, 4 * H }, 0.08, null);
    try pushBf16(a, rand, &entries, &owned_u8, "hidden_norm.weight", &.{H}, 0.0, 1.0);
    try pushBf16(a, rand, &entries, &owned_u8, "norm.weight", &.{H}, 0.0, 1.0);
    try pushBf16(a, rand, &entries, &owned_u8, "confidence_head.proj.weight", &.{ 1, H + mr }, 0.02, null);
    try pushBf16(a, rand, &entries, &owned_u8, "confidence_head.proj.bias", &.{1}, 0.0, -2.0);
    if (transitions.len == 0) {
        try pushBf16(a, rand, &entries, &owned_u8, "markov_head.markov_w1.weight", &.{ V, mr }, 0.6, null);
        try pushBf16(a, rand, &entries, &owned_u8, "markov_head.markov_w2.weight", &.{ V, mr }, 0.6, null);
    } else {
        const raw_w1 = try a.alloc(u8, V * mr * 2);
        try owned_u8.append(a, raw_w1);
        @memset(raw_w1, 0);
        const raw_w2 = try a.alloc(u8, V * mr * 2);
        try owned_u8.append(a, raw_w2);
        @memset(raw_w2, 0);
        const w1_vals: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw_w1));
        const w2_vals: []u16 = @alignCast(std.mem.bytesAsSlice(u16, raw_w2));
        for (transitions, 0..) |tr, idx| {
            if (idx >= mr) break;
            w1_vals[@as(usize, tr.prev) * mr + idx] = f32ToBf16(8.0);
            w2_vals[@as(usize, tr.next) * mr + idx] = f32ToBf16(8.0);
        }
        try entries.append(a, .{ .name = "markov_head.markov_w1.weight", .dtype = "BF16", .shape = .{ V, mr }, .rank = 2, .bytes = raw_w1 });
        try entries.append(a, .{ .name = "markov_head.markov_w2.weight", .dtype = "BF16", .shape = .{ V, mr }, .rank = 2, .bytes = raw_w2 });
    }

    for (0..L) |li| {
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.input_layernorm.weight", .{li}), &.{H}, 0.0, 1.0);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.post_attention_layernorm.weight", .{li}), &.{H}, 0.0, 1.0);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.self_attn.q_norm.weight", .{li}), &.{hd}, 0.0, 1.0);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.self_attn.k_norm.weight", .{li}), &.{hd}, 0.0, 1.0);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.self_attn.q_proj.weight", .{li}), &.{ Q, H }, 0.08, null);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.self_attn.k_proj.weight", .{li}), &.{ KV, H }, 0.08, null);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.self_attn.v_proj.weight", .{li}), &.{ KV, H }, 0.08, null);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.self_attn.o_proj.weight", .{li}), &.{ H, Q }, 0.08, null);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.mlp.gate_proj.weight", .{li}), &.{ I, H }, 0.08, null);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.mlp.up_proj.weight", .{li}), &.{ I, H }, 0.08, null);
        try pushBf16(a, rand, &entries, &owned_u8, try nm(a, &owned_str, "layers.{d}.mlp.down_proj.weight", .{li}), &.{ H, I }, 0.08, null);
    }

    try writeSafetensors(a, io, dir, "model.safetensors", entries.items);
}

test "ErgoDsparkConfig parses published Amazon-FMR/Ergo-dspark config and refuses invalid geometry" {
    const a = std.testing.allocator;
    const published =
        \\{
        \\  "architectures": ["DSparkDraftModel"],
        \\  "block_size": 8,
        \\  "confidence_head_with_markov": true,
        \\  "dflash_config": {
        \\    "enable_confidence_head": true,
        \\    "confidence_head_with_markov": true,
        \\    "markov_rank": 256,
        \\    "mask_token_id": 4,
        \\    "target_layer_ids": [1, 16, 31, 46, 61]
        \\  },
        \\  "enable_confidence_head": true,
        \\  "head_dim": 128,
        \\  "hidden_size": 8192,
        \\  "intermediate_size": 16384,
        \\  "markov_rank": 256,
        \\  "num_attention_heads": 64,
        \\  "num_hidden_layers": 5,
        \\  "num_key_value_heads": 8,
        \\  "rms_norm_eps": 1e-12,
        \\  "rope_theta": 1000000,
        \\  "sliding_window": 32768,
        \\  "vocab_size": 262144
        \\}
    ;
    const c = try dspark_mod.ErgoDsparkConfig.parseJson(a, published);
    try std.testing.expectEqual(@as(u32, 8192), c.hidden_size);
    try std.testing.expectEqual(@as(u32, 16384), c.intermediate_size);
    try std.testing.expectEqual(@as(u32, 5), c.num_layers);
    try std.testing.expectEqual(@as(u32, 8), c.block_size);
    try std.testing.expectEqual(@as(u32, 4), c.mask_token_id);
    try std.testing.expectEqual(@as(u32, 256), c.markov_rank);
    try std.testing.expectEqual(@as(u32, 5), c.num_target_taps);
    try std.testing.expectEqual(@as(u32, 61), c.target_layer_ids[4]);

    // Refusals: non-divisible heads, bad block_size, unsupported head_dim
    const bad_heads =
        \\{"hidden_size":8192,"intermediate_size":16384,"num_hidden_layers":5,"num_attention_heads":9,"num_key_value_heads":8,"head_dim":128,"block_size":8,"sliding_window":32}
    ;
    try std.testing.expectError(error.InvalidHeadGeometry, dspark_mod.ErgoDsparkConfig.parseJson(a, bad_heads));

    const bad_block =
        \\{"hidden_size":8192,"intermediate_size":16384,"num_hidden_layers":5,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":128,"block_size":1,"sliding_window":32}
    ;
    try std.testing.expectError(error.InvalidBlockSize, dspark_mod.ErgoDsparkConfig.parseJson(a, bad_block));

    const bad_block_hi =
        \\{"hidden_size":8192,"intermediate_size":16384,"num_hidden_layers":5,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":128,"block_size":9,"sliding_window":32}
    ;
    try std.testing.expectError(error.InvalidBlockSize, dspark_mod.ErgoDsparkConfig.parseJson(a, bad_block_hi));

    const bad_hd =
        \\{"hidden_size":8192,"intermediate_size":16384,"num_hidden_layers":5,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":64,"block_size":8,"sliding_window":32}
    ;
    try std.testing.expectError(error.UnsupportedHeadDim, dspark_mod.ErgoDsparkConfig.parseJson(a, bad_hd));
}

test "ErgoDspark block-8 greedy parity (qk4 & bf16), confidence early-stop, and sampled generation" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const tgt_dir = try std.fmt.allocPrint(a, "{s}/ergo_tgt", .{root});
    defer a.free(tgt_dir);
    const dr_dir = try std.fmt.allocPrint(a, "{s}/ergo_dr", .{root});
    defer a.free(dr_dir);

    try ergo_model_test.buildSyntheticErgoDir(a, io, tmp.dir, "ergo_tgt", .{ .shared_in_tfq5 = true });
    try buildSyntheticDsparkDir(a, io, tmp.dir, "ergo_dr");

    const prompt = [_]u32{ 2, 11, 27, 43, 59, 71, 83, 97, 101, 113 };
    const max_new: usize = 16;

    // 1. Plain undrafted greedy baseline
    var m_plain = try model_mod.Model.init(a, &ctx, tgt_dir, .{ .max_context = 64, .max_rows = 16 });
    defer m_plain.deinit();
    var plain_toks: std.ArrayList(u32) = .empty;
    defer plain_toks.deinit(a);
    {
        var nxt = try m_plain.prefill(&prompt, 16);
        try plain_toks.append(a, nxt);
        while (plain_toks.items.len < max_new) {
            nxt = try m_plain.step(nxt);
            try plain_toks.append(a, nxt);
        }
    }

    // 2. Drafted greedy with qk4_g64 drafter -> exact token-for-token parity
    {
        var m = try model_mod.Model.init(a, &ctx, tgt_dir, .{ .max_context = 64, .max_rows = 16, .capture_taps = true });
        defer m.deinit();
        var dr = try dspark_mod.ErgoDspark.init(a, &ctx, &m, dr_dir, .{ .bf16_weights = false });
        defer dr.deinit();
        var dec = dspark_mod.ErgoDsparkDecoder.init(a, &dr);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        const st_qk = try dec.generate(&prompt, max_new, false, &got, a, null, null);
        try std.testing.expectEqual(max_new, st_qk.tokens_generated);
        try std.testing.expect(st_qk.drafts_proposed > 0);
        try std.testing.expectEqualSlices(u32, plain_toks.items, got.items);
    }

    // 3. Drafted greedy with BF16 drafter + high confidence threshold (triggers early stop) -> exact parity
    {
        var m = try model_mod.Model.init(a, &ctx, tgt_dir, .{ .max_context = 64, .max_rows = 16, .capture_taps = true });
        defer m.deinit();
        var dr = try dspark_mod.ErgoDspark.init(a, &ctx, &m, dr_dir, .{ .bf16_weights = true, .confidence_threshold = 0.99 });
        defer dr.deinit();
        var dec = dspark_mod.ErgoDsparkDecoder.init(a, &dr);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        const st_bf = try dec.generate(&prompt, max_new, false, &got, a, null, null);
        try std.testing.expectEqual(max_new, st_bf.tokens_generated);
        try std.testing.expectEqualSlices(u32, plain_toks.items, got.items);
        // Bias = -2.0 -> sigmoid(~-2.0) < 0.99, so confidence early-stop trims proposals down to 0 drafts
        try std.testing.expectEqual(@as(usize, 0), st_bf.drafts_proposed);
    }

    // 4. Sampled decoding (T=0.8, top_p=0.95, top_k=40, seed=42): full token-array parity vs target-only
    const sp = samp_mod.SamplingParams{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .seed = 42 };
    var plain_sampled: std.ArrayList(u32) = .empty;
    defer plain_sampled.deinit(a);
    try runPlainSampled(a, &m_plain, &prompt, max_new, sp, &plain_sampled);
    try std.testing.expect(!std.mem.eql(u32, plain_toks.items, plain_sampled.items));

    var got_s: std.ArrayList(u32) = .empty;
    defer got_s.deinit(a);
    const st_qk_s = try runDraftedSampled(a, &ctx, tgt_dir, dr_dir, .{ .bf16_weights = false }, &prompt, max_new, false, null, sp, &got_s);
    try std.testing.expectEqual(max_new, st_qk_s.tokens_generated);
    try std.testing.expect(st_qk_s.drafts_proposed > 0);
    try std.testing.expectEqualSlices(u32, plain_sampled.items, got_s.items);

    got_s.clearRetainingCapacity();
    const st_bf_s = try runDraftedSampled(a, &ctx, tgt_dir, dr_dir, .{ .bf16_weights = true, .confidence_threshold = 0.99 }, &prompt, max_new, false, null, sp, &got_s);
    try std.testing.expectEqual(max_new, st_bf_s.tokens_generated);
    try std.testing.expectEqual(@as(usize, 0), st_bf_s.drafts_proposed);
    try std.testing.expectEqualSlices(u32, plain_sampled.items, got_s.items);
}

fn runPlainSampled(
    a: std.mem.Allocator,
    m: *model_mod.Model,
    prompt: []const u32,
    max_new: usize,
    sp: samp_mod.SamplingParams,
    out: *std.ArrayList(u32),
) !void {
    out.clearRetainingCapacity();
    m.reset();
    var rng = samp_mod.Rng.init(sp.seed);
    _ = try m.prefill(prompt, 16);
    var nxt = try m.sampleRow(0, sp, &rng);
    try out.append(a, nxt);
    while (out.items.len < max_new) {
        _ = try m.stepWithLogits(nxt);
        nxt = try m.sampleRow(0, sp, &rng);
        try out.append(a, nxt);
    }
}

fn runDraftedSampled(
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    tgt_dir: []const u8,
    dr_dir: []const u8,
    opts: dspark_mod.ErgoDsparkOptions,
    prompt: []const u32,
    max_new: usize,
    stop_on_eos: bool,
    override_eos: ?u32,
    sp: samp_mod.SamplingParams,
    out: *std.ArrayList(u32),
) !@import("speculate.zig").SpecStats {
    var m = try model_mod.Model.init(a, ctx, tgt_dir, .{ .max_context = 64, .max_rows = 16, .capture_taps = true });
    defer m.deinit();
    if (override_eos) |eid| {
        m.c.eos_ids[0] = eid;
        m.c.eos_count = 1;
    }
    var dr = try dspark_mod.ErgoDspark.init(a, ctx, &m, dr_dir, opts);
    defer dr.deinit();
    var dec = dspark_mod.ErgoDsparkDecoder.init(a, &dr);
    return dec.generateSampled(prompt, max_new, stop_on_eos, sp, out, a, null, null);
}

fn bf16Val(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "ErgoDspark VanillaMarkov chain and confidence head match exact CPU reference" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const tgt_dir = try std.fmt.allocPrint(a, "{s}/ergo_tgt", .{root});
    defer a.free(tgt_dir);
    const dr_dir = try std.fmt.allocPrint(a, "{s}/ergo_dr", .{root});
    defer a.free(dr_dir);

    try ergo_model_test.buildSyntheticErgoDir(a, io, tmp.dir, "ergo_tgt", .{ .shared_in_tfq5 = true });
    try buildSyntheticDsparkDir(a, io, tmp.dir, "ergo_dr");

    var m = try model_mod.Model.init(a, &ctx, tgt_dir, .{ .max_context = 64, .max_rows = 16, .capture_taps = true });
    defer m.deinit();
    var dr = try dspark_mod.ErgoDspark.init(a, &ctx, &m, dr_dir, .{ .bf16_weights = true });
    defer dr.deinit();

    const prompt = [_]u32{ 2, 11, 27, 43, 59, 71 };
    const pending = try m.prefill(&prompt, 16);
    try dr.absorbContiguous(prompt.len);

    const prop = try dr.proposeBlock(pending, 0.0);
    const B: usize = dr.c.block_size;
    const gamma: usize = B;
    const V: usize = dr.c.vocab_size;
    const H: usize = dr.c.hidden_size;
    const R: usize = dr.c.markov_rank;
    try std.testing.expectEqual(B + 1, prop.len);
    try std.testing.expectEqual(pending, prop.tokens[0]);

    const logits = dr.logits_buf.slice(u16, gamma * V);
    const normed = dr.normed_buf.slice(u16, gamma * H);
    const mw1_ref = dr.markov_w1.?;
    const mw2_ref = dr.markov_w2.?;
    const cw_ref = dr.conf_weight.?;
    const mw1: [*]const u16 = @ptrCast(@alignCast(mw1_ref.ptr));
    const mw2: [*]const u16 = @ptrCast(@alignCast(mw2_ref.ptr));
    const cw: [*]const u16 = @ptrCast(@alignCast(cw_ref.ptr));
    const gpu_conf = dr.conf_out_buf.slice(f32, gamma);

    var prev: u32 = pending;
    var flipped_from_unary: usize = 0;
    for (0..gamma) |s| {
        var unary_best_v: f32 = -std.math.inf(f32);
        var unary_best_i: u32 = 0;
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (0..V) |v| {
            const base = bf16Val(logits[s * V + v]);
            if (base > unary_best_v) {
                unary_best_v = base;
                unary_best_i = @intCast(v);
            }
            var dot: f32 = 0.0;
            for (0..R) |r| {
                dot += bf16Val(mw2[v * R + r]) * bf16Val(mw1[@as(usize, prev) * R + r]);
            }
            const score = base + dot;
            if (score > best_v or (score == best_v and @as(u32, @intCast(v)) < best_i)) {
                best_v = score;
                best_i = @intCast(v);
            }
        }
        try std.testing.expectEqual(best_i, prop.tokens[s + 1]);
        if (best_i != unary_best_i) flipped_from_unary += 1;

        var c_acc: f32 = dr.conf_bias;
        for (0..H) |c| c_acc += bf16Val(normed[s * H + c]) * bf16Val(cw[c]);
        for (0..R) |r| c_acc += bf16Val(mw1[@as(usize, prev) * R + r]) * bf16Val(cw[H + r]);
        const exp_conf: f32 = 1.0 / (1.0 + @exp(-c_acc));
        try std.testing.expectApproxEqAbs(exp_conf, gpu_conf[s], 1e-4);
        prev = best_i;
    }
    try std.testing.expect(flipped_from_unary > 0);
}

test "ErgoDspark init error cleans up without double-free or leaks" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const tgt_dir = try std.fmt.allocPrint(a, "{s}/ergo_tgt_err", .{root});
    defer a.free(tgt_dir);
    try ergo_model_test.buildSyntheticErgoDir(a, io, tmp.dir, "ergo_tgt_err", .{ .shared_in_tfq5 = true });

    // Valid config + empty safetensors triggers failure after `d` is constructed (missing hidden_norm.weight).
    try tmp.dir.createDirPath(io, "ergo_dr_broken");
    {
        var sub = try tmp.dir.openDir(io, "ergo_dr_broken", .{});
        defer sub.close(io);
        const cfg_json =
            \\{"hidden_size":128,"intermediate_size":256,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":128,"vocab_size":256,"rms_norm_eps":1e-12,"rope_theta":1000000,"block_size":8,"sliding_window":32,"markov_rank":32,"enable_confidence_head":false,"dflash_config":{"mask_token_id":4,"target_layer_ids":[0,1,2,3]}}
        ;
        try sub.writeFile(io, .{ .sub_path = "config.json", .data = cfg_json });
        const empty_st = [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0, '{', '}' };
        try sub.writeFile(io, .{ .sub_path = "model.safetensors", .data = &empty_st });
    }
    const dr_dir = try std.fmt.allocPrint(a, "{s}/ergo_dr_broken", .{root});
    defer a.free(dr_dir);

    var m = try model_mod.Model.init(a, &ctx, tgt_dir, .{ .max_context = 64, .max_rows = 16, .capture_taps = true });
    defer m.deinit();
    try std.testing.expectError(error.MissingTensor, dspark_mod.ErgoDspark.init(a, &ctx, &m, dr_dir, .{}));
}

test "ErgoDspark sampled verification matches target-only across full-block bonus, partial accept, and EOS" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const tgt_dir = try std.fmt.allocPrint(a, "{s}/ergo_tgt_samp", .{root});
    defer a.free(tgt_dir);
    const dr_dir = try std.fmt.allocPrint(a, "{s}/ergo_dr_samp", .{root});
    defer a.free(dr_dir);

    try ergo_model_test.buildSyntheticErgoDir(a, io, tmp.dir, "ergo_tgt_samp", .{ .shared_in_tfq5 = true });

    const prompt = [_]u32{ 2, 11, 27, 43, 59, 71, 83, 97, 101, 113 };
    const max_new: usize = 24;
    var sp = samp_mod.SamplingParams{ .temperature = 0.8, .top_p = 0.95, .top_k = 40, .seed = 1337 };

    // 1. Choose a seed whose first 13 sampled tokens are distinct so a first-order Markov head
    //    forces both a full 8-draft accept + bonus round and a partial-accept + rejection round.
    var m_plain = try model_mod.Model.init(a, &ctx, tgt_dir, .{ .max_context = 64, .max_rows = 16 });
    defer m_plain.deinit();
    var plain_sampled: std.ArrayList(u32) = .empty;
    defer plain_sampled.deinit(a);
    var found_distinct = false;
    for (0..32) |bump| {
        sp.seed = 1337 + bump;
        try runPlainSampled(a, &m_plain, &prompt, max_new, sp, &plain_sampled);
        var seen: [256]bool = @splat(false);
        var ok = true;
        for (plain_sampled.items[0..13]) |tok| {
            if (seen[tok]) {
                ok = false;
                break;
            }
            seen[tok] = true;
        }
        if (ok) {
            found_distinct = true;
            break;
        }
    }
    try std.testing.expect(found_distinct);

    // 2. Guide Markov head: round 1 matches all 8 drafts (bonus = items[9]); round 2 matches 3 then mismatches.
    var transitions: [12]MarkovTransition = undefined;
    for (0..8) |i| transitions[i] = .{ .prev = plain_sampled.items[i], .next = plain_sampled.items[i + 1] };
    for (9..12) |i| transitions[i - 1] = .{ .prev = plain_sampled.items[i], .next = plain_sampled.items[i + 1] };
    transitions[11] = .{ .prev = plain_sampled.items[12], .next = (plain_sampled.items[13] + 1) % 256 };
    try buildSyntheticDsparkDirWithTransitions(a, io, tmp.dir, "ergo_dr_samp", &transitions);

    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(a);
    // 3. Exact 1-round full-block accept (8/8 drafts + bonus token = 10 total tokens)
    const st_full = try runDraftedSampled(a, &ctx, tgt_dir, dr_dir, .{ .bf16_weights = true }, &prompt, 10, false, null, sp, &got);
    try std.testing.expectEqual(@as(usize, 10), st_full.tokens_generated);
    try std.testing.expectEqual(@as(usize, 1), st_full.rounds);
    try std.testing.expectEqual(@as(usize, 8), st_full.drafts_proposed);
    try std.testing.expectEqual(@as(usize, 8), st_full.drafts_accepted);
    try std.testing.expectEqualSlices(u32, plain_sampled.items[0..10], got.items);

    // 4. Full 24-token sampled parity across full-block bonus + partial accept + rejection recovery
    got.clearRetainingCapacity();
    const st_all = try runDraftedSampled(a, &ctx, tgt_dir, dr_dir, .{ .bf16_weights = true }, &prompt, max_new, false, null, sp, &got);
    try std.testing.expectEqual(max_new, st_all.tokens_generated);
    try std.testing.expect(st_all.drafts_accepted >= 11);
    try std.testing.expect(st_all.drafts_accepted < st_all.drafts_proposed);
    try std.testing.expectEqualSlices(u32, plain_sampled.items, got.items);

    // 5. EOS mid-block (index 4) and EOS on bonus token (index 9) both stop at exact target-only prefix
    for ([_]usize{ 4, 9 }) |eos_idx| {
        got.clearRetainingCapacity();
        const st_eos = try runDraftedSampled(a, &ctx, tgt_dir, dr_dir, .{ .bf16_weights = true }, &prompt, max_new, true, plain_sampled.items[eos_idx], sp, &got);
        try std.testing.expectEqual(eos_idx, st_eos.tokens_generated);
        try std.testing.expectEqualSlices(u32, plain_sampled.items[0..eos_idx], got.items);
    }
}
