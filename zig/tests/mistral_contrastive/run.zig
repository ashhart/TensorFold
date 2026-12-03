//! Verify Mistral-Multimodal-Embed-1B on Metal against PyTorch HF golden fixtures (text, images, video).
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const mc = tf.mistral_contrastive;
const tok_mod = @import("tokenizer");

fn readF32(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]f32 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(256 << 20));
    defer a.free(bytes);
    if (bytes.len % 4 != 0) return error.BadFixtureLength;
    const out = try a.alloc(f32, bytes.len / 4);
    for (out, 0..) |*slot, i| {
        slot.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
    }
    return out;
}

fn cosine(a_vec: []const f32, b_vec: []const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a_vec, b_vec) |x, y| {
        dot += @as(f64, x) * y;
        na += @as(f64, x) * x;
        nb += @as(f64, y) * y;
    }
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn decodeVideoFromMp4(a: std.mem.Allocator, io: std.Io, mp4_path: []const u8) !api.PreparedEmbeddingVideo {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, mp4_path, a, .limited(64 << 20));
    defer a.free(bytes);
    const Dec = struct {
        v: api.tfvideo.Video,
        const Into = struct {
            sink: api.FrameSink,
            pub fn take(s: Into, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
                try s.sink.take(s.sink.ctx, k, rgb, w, h, stride);
            }
        };
        fn decode(ctx: *anyopaque, indices: []const u32, sink: api.FrameSink) anyerror!void {
            const d: *@This() = @ptrCast(@alignCast(ctx));
            try d.v.frames(indices, Into{ .sink = sink });
        }
    };
    var d = Dec{ .v = try api.tfvideo.Video.open(bytes) };
    defer d.v.close();
    const info = d.v.info;
    return mc.video.prepare(a, .{
        .frames = @intCast(info.frames),
        .rate_num = @intCast(info.rate_num),
        .rate_den = @intCast(info.rate_den),
        .width = @intCast(info.width),
        .height = @intCast(info.height),
        .ctx = &d,
        .decode = Dec.decode,
    });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) {
        std.debug.print("usage: tf-mistral-embed-run <model-dir> <fixtures-dir>\n", .{});
        return error.Usage;
    }
    const model_dir = args[1];
    const fix_dir = args[2];
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    const e = try mc.Engine.load(gpa, init.io, model_dir);
    defer e.deinit();
    try e.size(2048);

    const tok_path = try std.fs.path.join(aa, &.{ model_dir, "tokenizer.json" });
    var tok = try tok_mod.loadTokenizer(init.io, gpa, tok_path);
    defer tok.deinit();

    const meta_path = try std.fs.path.join(aa, &.{ fix_dir, "meta.json" });
    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, meta_path, aa, .limited(1 << 20));
    const meta = try std.json.parseFromSlice(std.json.Value, aa, meta_bytes, .{});
    const d = e.spec.projection_dim;

    var min_cos: f64 = 1.0;

    // 1. Texts: verify tokenizer IDs against fixture token_ids and compare embeddings.
    const gold_txt_bf16 = try readF32(aa, init.io, try std.fs.path.join(aa, &.{ fix_dir, "text_emb_bf16.f32" }));
    const gold_txt_fp32 = try readF32(aa, init.io, try std.fs.path.join(aa, &.{ fix_dir, "text_emb_fp32.f32" }));
    const prompts = meta.value.object.get("prompts").?.array.items;
    const gold_ids_arr = meta.value.object.get("token_ids").?.array.items;
    var text_embs = try aa.alloc(f32, prompts.len * d);
    var text_tok_flat: std.ArrayList(u32) = .empty;
    var text_spans = try aa.alloc(api.EmbeddingTextSpan, prompts.len);
    for (prompts, gold_ids_arr, 0..) |p_val, g_val, i| {
        const raw_ids = try tok.encode(aa, p_val.string);
        const ids = try aa.alloc(u32, raw_ids.len + 2);
        ids[0] = 1;
        @memcpy(ids[1 .. 1 + raw_ids.len], raw_ids);
        ids[ids.len - 1] = 2;
        if (ids.len != g_val.array.items.len) return error.TokenizerLengthMismatch;
        for (ids, g_val.array.items) |got_id, want_v| {
            if (got_id != @as(u32, @intCast(want_v.integer))) return error.TokenizerIdMismatch;
        }
        const got = text_embs[i * d ..][0..d];
        const t_start: u32 = @intCast(text_tok_flat.items.len);
        try text_tok_flat.appendSlice(aa, ids);
        text_spans[i] = .{ .start = t_start, .end = @intCast(text_tok_flat.items.len) };
        try e.runText(ids, got);
        const cb = cosine(got, gold_txt_bf16[i * d ..][0..d]);
        const cf = cosine(got, gold_txt_fp32[i * d ..][0..d]);
        min_cos = @min(min_cos, @min(cb, cf));
        std.debug.print("TEXT[{d}] len={d} cos_bf16={d:.6} cos_fp32={d:.6}\n", .{ i, ids.len, cb, cf });
    }

    // 2. Images (keep_ratio 448)
    const img_files = [_][]const u8{ "landscape.png", "portrait.jpg", "square.png" };
    const gold_img_bf16 = try readF32(aa, init.io, try std.fs.path.join(aa, &.{ fix_dir, "img_kr_emb_bf16.f32" }));
    const gold_img_fp32 = try readF32(aa, init.io, try std.fs.path.join(aa, &.{ fix_dir, "img_kr_emb_fp32.f32" }));
    var img_embs = try aa.alloc(f32, img_files.len * d);
    var img0_prep: api.PreparedImage = undefined;
    for (img_files, 0..) |name, i| {
        const img_bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, try std.fs.path.join(aa, &.{ fix_dir, name }), aa, .limited(32 << 20));
        const prep = try mc.image.prepare(init.io, aa, img_bytes);
        if (i == 0) img0_prep = prep;
        const got = img_embs[i * d ..][0..d];
        try e.runImage(prep.pixels, prep.gh, prep.gw, got);
        const cb = cosine(got, gold_img_bf16[i * d ..][0..d]);
        const cf = cosine(got, gold_img_fp32[i * d ..][0..d]);
        min_cos = @min(min_cos, @min(cb, cf));
        std.debug.print("IMG[{d}] ({s}) grid={d}x{d} cos_bf16={d:.6} cos_fp32={d:.6}\n", .{ i, name, prep.gh, prep.gw, cb, cf });
    }

    // 3. Video (clip.mp4, 16 frames @ 224)
    const gold_vid_bf16 = try readF32(aa, init.io, try std.fs.path.join(aa, &.{ fix_dir, "vid_emb_bf16.f32" }));
    const gold_vid_fp32 = try readF32(aa, init.io, try std.fs.path.join(aa, &.{ fix_dir, "vid_emb_fp32.f32" }));
    const vprep = try decodeVideoFromMp4(aa, init.io, try std.fs.path.join(aa, &.{ fix_dir, "clip.mp4" }));
    const vid_emb = try aa.alloc(f32, d);
    try e.runVideo(vprep.pixels, vprep.frames, vprep.gh, vprep.gw, vid_emb);
    const vcb = cosine(vid_emb, gold_vid_bf16);
    const vcf = cosine(vid_emb, gold_vid_fp32);
    min_cos = @min(min_cos, @min(vcb, vcf));
    std.debug.print("VIDEO frames={d} grid={d}x{d} cos_bf16={d:.6} cos_fp32={d:.6}\n", .{ vprep.frames, vprep.gh, vprep.gw, vcb, vcf });

    // 4. Mixed-batch integration test: text runs at row offsets i=1..2 and i=4 after image and video.
    const mix_items = [_]api.EmbeddingItem{
        .{ .image = .{ .pixels = img0_prep.pixels, .gh = img0_prep.gh, .gw = img0_prep.gw } },
        .{ .text = text_spans[0] },
        .{ .text = text_spans[1] },
        .{ .video = .{ .pixels = vprep.pixels, .frames = vprep.frames, .gh = vprep.gh, .gw = vprep.gw } },
        .{ .text = text_spans[2] },
    };
    const mix_out = try aa.alloc(f32, mix_items.len * d);
    var mix_tokens: [mix_items.len]u32 = @splat(0);
    try e.runBatch(text_tok_flat.items, .{
        .ends = &.{},
        .items = &mix_items,
        .dimensions = d,
        .output = mix_out,
        .tokens_out = &mix_tokens,
    }, mix_out);
    const want_mix_tokens = [_]u32{
        img0_prep.tokens,
        text_spans[0].end - text_spans[0].start,
        text_spans[1].end - text_spans[1].start,
        vprep.tokens,
        text_spans[2].end - text_spans[2].start,
    };
    if (!std.mem.eql(u32, &mix_tokens, &want_mix_tokens)) return error.MixedBatchTokenUsageMismatch;
    const solo_refs = [_][]const f32{
        img_embs[0..d],
        text_embs[0..d],
        text_embs[d .. 2 * d],
        vid_emb,
        text_embs[2 * d .. 3 * d],
    };
    var mix_min_cos: f64 = 1.0;
    for (solo_refs, 0..) |want, mi| {
        const c_mix = cosine(mix_out[mi * d ..][0..d], want);
        mix_min_cos = @min(mix_min_cos, c_mix);
        if (c_mix < 0.99999) return error.MixedBatchMismatch;
    }
    std.debug.print("MIXED-BATCH[img0,text0,text1,vid,text2] min_cos_vs_solo={d:.6}\n", .{mix_min_cos});

    std.debug.print("CROSS-MODAL text0 vs img0..2 = ({d:.4}, {d:.4}, {d:.4}); text3 vs vid = {d:.4}\n", .{
        cosine(text_embs[0..d], img_embs[0..d]),
        cosine(text_embs[0..d], img_embs[d .. 2 * d]),
        cosine(text_embs[0..d], img_embs[2 * d .. 3 * d]),
        cosine(text_embs[3 * d .. 4 * d], vid_emb),
    });

    if (args.len > 3 and std.mem.eql(u8, args[3], "--bench")) {
        const io = init.io;
        var out_tmp: [1024]f32 = undefined;
        var t_ids: [256]u32 = undefined;
        const p0_ids = try tok.encode(aa, prompts[0].string);
        const t0 = try aa.alloc(u32, p0_ids.len + 2);
        t0[0] = 1;
        @memcpy(t0[1 .. 1 + p0_ids.len], p0_ids);
        t0[t0.len - 1] = 2;
        for (0..t_ids.len) |idx| t_ids[idx] = t0[idx % t0.len];
        const prep_png = try mc.image.prepare(io, aa, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(aa, &.{ fix_dir, "landscape.png" }), aa, .limited(32 << 20)));
        const prep_jpg = try mc.image.prepare(io, aa, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(aa, &.{ fix_dir, "portrait.jpg" }), aa, .limited(32 << 20)));
        const batch_tok = try aa.alloc(u32, 51);
        var bpos: usize = 0;
        var bends: [4]u32 = undefined;
        for (prompts, 0..) |pv, bi| {
            const ri = try tok.encode(aa, pv.string);
            batch_tok[bpos] = 1;
            @memcpy(batch_tok[bpos + 1 .. bpos + 1 + ri.len], ri);
            batch_tok[bpos + 1 + ri.len] = 2;
            bpos += ri.len + 2;
            bends[bi] = @intCast(bpos);
        }
        var bout: [4 * 1024]f32 = undefined;
        const cases = [_][]const u8{ "text9", "text256", "text4x", "img_png", "img_jpg", "vid16f" };
        for (cases, 0..) |label, ci| {
            for (0..2) |_| {
                switch (ci) {
                    0 => try e.runText(t0, &out_tmp),
                    1 => try e.runText(&t_ids, &out_tmp),
                    2 => try e.runBatch(batch_tok, .{ .ends = &bends, .dimensions = 1024, .output = &bout }, &bout),
                    3 => try e.runImage(prep_png.pixels, prep_png.gh, prep_png.gw, &out_tmp),
                    4 => try e.runImage(prep_jpg.pixels, prep_jpg.gh, prep_jpg.gw, &out_tmp),
                    5 => try e.runVideo(vprep.pixels, vprep.frames, vprep.gh, vprep.gw, &out_tmp),
                    else => unreachable,
                }
            }
            var best: u64 = std.math.maxInt(u64);
            for (0..5) |_| {
                const start_ns = std.Io.Clock.awake.now(io).nanoseconds;
                switch (ci) {
                    0 => try e.runText(t0, &out_tmp),
                    1 => try e.runText(&t_ids, &out_tmp),
                    2 => try e.runBatch(batch_tok, .{ .ends = &bends, .dimensions = 1024, .output = &bout }, &bout),
                    3 => try e.runImage(prep_png.pixels, prep_png.gh, prep_png.gw, &out_tmp),
                    4 => try e.runImage(prep_jpg.pixels, prep_jpg.gh, prep_jpg.gw, &out_tmp),
                    5 => try e.runVideo(vprep.pixels, vprep.frames, vprep.gh, vprep.gw, &out_tmp),
                    else => unreachable,
                }
                const dt: u64 = @intCast(std.Io.Clock.awake.now(io).nanoseconds - start_ns);
                best = @min(best, dt);
            }
            std.debug.print("GPU-ONLY {s}: min={d:.2}ms\n", .{ label, @as(f64, @floatFromInt(best)) / 1e6 });
        }
    }
    if (min_cos < 0.999) return error.OracleQualificationFailed;
    std.debug.print("PASS all HF oracle cosines >= 0.999 (min={d:.6})\n", .{min_cos});
}
