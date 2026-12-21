const std = @import("std");
const mtl = @import("metal4.zig");
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const spec_mod = @import("speculate.zig");
const draft_mod = @import("drafter.zig");
const ergo_dspark_mod = @import("ergo_dspark.zig");
const cross_mod = @import("cross_draft.zig");
const samp_mod = @import("sampler.zig");
const batch_mod = @import("batch.zig");
const srv_mod = @import("server.zig");
const pcache_mod = @import("prefix_cache.zig");
const rewind_mod = @import("dual_rewind.zig");
const conv_mod = @import("convert.zig");
const tfq3_conv = @import("tfq3_convert.zig");
const vision_mod = @import("vision.zig");
const st = @import("safetensors.zig");
const main_check = @import("main_check.zig");
const main_draft_check = @import("main_draft_check.zig");
const main_bench = @import("main_bench.zig");
const main_demo = @import("main_demo.zig");
const main_convert = @import("main_convert.zig");
const cmdConvert = main_convert.cmdConvert;
const cmdDualRewind = main_demo.cmdDualRewind;
const cmdNeedleDemo = main_demo.cmdNeedleDemo;
const cmdTimeline = main_demo.cmdTimeline;
const cmdBench = main_bench.cmdBench;
const cmdWaveBench = main_bench.cmdWaveBench;
const cmdCacheBench = main_bench.cmdCacheBench;
const cmdRoofline = main_bench.cmdRoofline;
const cmdDflashCheck = main_draft_check.cmdDflashCheck;
const cmdCrossCheck = main_draft_check.cmdCrossCheck;
const cmdVerify = main_check.cmdVerify;
const cmdGolden = main_check.cmdGolden;
const cmdSpecCheck = main_check.cmdSpecCheck;

pub const Model = model_mod.Model;
pub const Tokenizer = tok_mod.Tokenizer;
pub const nowMs = model_mod.nowMs;

extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

pub const version_str = "0.4.0";

fn writeStdout(bytes: []const u8) void {
    var off: usize = 0;
    while (off < bytes.len) {
        const n = write(1, bytes.ptr + off, bytes.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

pub fn main(init: std.process.Init) !u8 {
    const a = std.heap.smp_allocator;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    if (args.len >= 2) {
        if (std.mem.eql(u8, args[1], "--version") or std.mem.eql(u8, args[1], "-V") or std.mem.eql(u8, args[1], "version")) {
            writeStdout("TensorFold mlx_tf " ++ version_str ++ "\n");
            return 0;
        }
        if (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "help")) {
            printUsage();
            return 0;
        }
    }

    if (args.len < 3) {
        printUsage();
        return 2;
    }

    const cmd = args[1];
    const model_dir = args[2];

    // Global runtime flags that can appear anywhere in args[3..]
    for (args[3..]) |arg| {
        if (std.mem.eql(u8, arg, "--bf16")) _ = setenv("MLX_TF_BF16", "1", 1);
    }

    if (std.mem.eql(u8, cmd, "convert")) {
        if (args.len < 4) {
            std.debug.print("usage: mlx_tf convert SRC_DIR DST_DIR [--format tfq|affine] [--bits 2..8] [--group-size 32|64|128] [--profile 3b|3.5b|4b|5b]\n", .{});
            return 2;
        }
        return cmdConvert(a, model_dir, args[3], args[4..]);
    }

    var ctx = try mtl.Context.init(1024);
    defer ctx.deinit();

    for (args[3..]) |arg| {
        if (std.mem.eql(u8, arg, "--force-simd")) ctx.force_simd = true;
    }

    if (std.mem.eql(u8, cmd, "inspect") or std.mem.eql(u8, cmd, "pack")) {
        return cmdInspect(a, &ctx, model_dir);
    } else if (std.mem.eql(u8, cmd, "verify")) {
        if (args.len < 5) {
            std.debug.print("usage: m4lm verify MODEL_DIR REF_JSON KEY\n", .{});
            return 2;
        }
        return cmdVerify(a, &ctx, model_dir, args[3], args[4]);
    } else if (std.mem.eql(u8, cmd, "generate")) {
        return cmdGenerate(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        return cmdServe(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "bench")) {
        return cmdBench(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "wave-bench")) {
        return cmdWaveBench(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "cache-bench")) {
        return cmdCacheBench(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "roofline")) {
        return cmdRoofline(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "tf-rewind") or std.mem.eql(u8, cmd, "dual-rewind")) {
        return cmdDualRewind(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "tf-rewind-demo") or std.mem.eql(u8, cmd, "needle-demo")) {
        return cmdNeedleDemo(a, &ctx, model_dir, args[3..]);
    } else if (std.mem.eql(u8, cmd, "golden")) {
        if (args.len < 5) {
            std.debug.print("usage: m4lm golden MODEL_DIR PROMPT_JSON EXPECTED_JSON [--limit N]\n", .{});
            return 2;
        }
        return cmdGolden(a, &ctx, model_dir, args[3], args[4], args[5..]);
    } else if (std.mem.eql(u8, cmd, "spec-check")) {
        return cmdSpecCheck(a, &ctx, model_dir);
    } else if (std.mem.eql(u8, cmd, "cross-check")) {
        if (args.len < 4) {
            std.debug.print("usage: m4lm cross-check TARGET_DIR DRAFT_DIR [--k 5]\n", .{});
            return 2;
        }
        return cmdCrossCheck(a, &ctx, model_dir, args[3], args[4..]);
    } else if (std.mem.eql(u8, cmd, "dflash-check")) {
        if (args.len < 4) {
            std.debug.print("usage: m4lm dflash-check TARGET_DIR DRAFTER_DIR\n", .{});
            return 2;
        }
        return cmdDflashCheck(a, &ctx, model_dir, args[3]);
    } else if (std.mem.eql(u8, cmd, "timeline")) {
        return cmdTimeline(a, &ctx, model_dir, args[3..]);
    }

    printUsage();
    return 2;
}

fn printUsage() void {
    std.debug.print(
        \\TensorFold mlx_tf {s} — Bare-Metal Apple Silicon LLM & VLM Engine (Zero Apple MLX)
        \\
        \\Commands:
        \\  mlx_tf inspect      MODEL_DIR [--bf16]
        \\  mlx_tf convert      SRC_DIR DST_DIR [--format tfq|affine] [--bits 2..8] [--group-size 32|64|128]
        \\                      [--profile 3b|3.5b|4b|5b] [--head-bits 3|4|5] [--keep-head-bf16]
        \\  mlx_tf generate     MODEL_DIR --prompt "..." [--image PATH ...] [--max-tokens N] [--max-context N]
        \\                      [--draft DFLASH] [--cross-draft DRAFT] [--temp F] [--top-p F] [--top-k N] [--min-p F]
        \\                      [--seed N] [--no-chat] [--think] [--no-spec] [--bf16] [--force-simd]
        \\  mlx_tf serve        MODEL_DIR [--host 127.0.0.1] [--port 8080] [--name NAME] [--max-context 8192]
        \\                      [--max-streams auto] [--draft DFLASH] [--cross-draft DRAFT] [--bf16] [--force-simd]
        \\  mlx_tf bench        MODEL_DIR [--prompt-len N] [--tokens N] [--warmup N] [--no-qmv] [--no-fused] [--bf16] [--force-simd]
        \\  mlx_tf roofline     MODEL_DIR [--tokens 64] [--prefill 512]
        \\  mlx_tf wave-bench   MODEL_DIR [--streams 16] [--tokens 128]
        \\  mlx_tf cache-bench  MODEL_DIR [--repeats 12]
        \\  mlx_tf tf-rewind    MODEL_DIR [--window 64] [--gen 64]
        \\  mlx_tf tf-rewind-demo MODEL_DIR [--repeats 14]
        \\  mlx_tf verify       MODEL_DIR REF_JSON KEY
        \\  mlx_tf golden       MODEL_DIR PROMPT_JSON EXPECTED_JSON [--limit N]
        \\  mlx_tf spec-check   MODEL_DIR [--force-simd]
        \\  mlx_tf cross-check  TARGET_DIR DRAFT_DIR [--k 5]
        \\  mlx_tf dflash-check TARGET_DIR DRAFTER_DIR
        \\  mlx_tf timeline     MODEL_DIR
        \\  mlx_tf --version | --help
        \\
    , .{version_str});
}

fn cmdInspect(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8) !u8 {
    const t0 = nowMs();
    const c = try cfg.ModelConfig.load(a, model_dir);
    var w = try weights.ModelWeights.load(a, ctx, c, model_dir);
    defer w.deinit();
    ctx.commitResidency();
    std.debug.print("Device: {s} (metal4={}, m5_tensor_ops={})\n", .{ ctx.deviceName(), ctx.has_metal4, ctx.has_tensor_ops });
    if (c.arch == .ergo) {
        std.debug.print("Config: arch=ergo hidden={d} layers={d} ({d} local[{d}] + {d} global NoPE, {d} dense + {d} MoE[{d}x top-{d} ReLU2]) vocab={d}\n", .{
            c.hidden_size, c.num_layers, c.numErgoLocalLayers(), c.local_attention_window, c.numErgoGlobalLayers(), c.num_dense_blocks, c.num_layers - c.num_dense_blocks, c.n_routed_experts, c.num_experts_per_tok, c.vocab_size,
        });
    } else if (c.arch == .nemotron_h) {
        std.debug.print("Config: arch=nemotron_h hidden={d} layers={d} ({d} Mamba-2 + {d} MoE[{d}x top-{d}] + {d} NoPE-GQA) vocab={d}\n", .{
            c.hidden_size, c.num_layers, c.numMambaLayers(), c.numMoeLayers(), c.n_routed_experts, c.num_experts_per_tok, c.numFullLayers(), c.vocab_size,
        });
    } else {
        std.debug.print("Config: arch={s} hidden={d} inter={d} layers={d} ({d} GDN + {d} GQA) vocab={d} tied={}\n", .{
            @tagName(c.arch), c.hidden_size, c.intermediate_size, c.num_layers, c.numLinearLayers(), c.numFullLayers(), c.vocab_size, c.tie_word_embeddings,
        });
    }
    std.debug.print("Packed {d:.1} MiB into {d} Metal buffers (tfq={}, tfq_trellis={}, tfq_trellis_moe_layers={d}) in {d:.1} ms.\n", .{
        @as(f64, @floatFromInt(w.total_bytes)) / (1024.0 * 1024.0),
        w.buffers.items.len,
        w.tfq3_store != null,
        w.tfq5_store != null,
        if (w.tfq5_store) |t5| t5.moe_layers.count() else 0,
        nowMs() - t0,
    });
    if (try vision_mod.VisionConfig.load(a, model_dir)) |vc| {
        std.debug.print("Vision : kind={s} hidden={d} depth={d} heads={d} patch={d} out_hidden={d}\n", .{
            @tagName(vc.kind), vc.hidden_size, vc.depth, vc.num_heads, vc.patch_size, vc.out_hidden_size,
        });
    }
    return 0;
}

fn streamTokCb(raw_ctx: ?*anyopaque, tok_id: u32) void {
    const tok: *const Tokenizer = @ptrCast(@alignCast(raw_ctx.?));
    writeStdout(tok.decodeToken(tok_id));
}

/// The cross-draft model prefills and steps every target token, so it needs the target's context, not 8192.
fn crossDraftOptions(target_max_context: u32) model_mod.Options {
    return .{ .max_context = target_max_context };
}

fn cmdGenerate(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var prompt: []const u8 = "Explain how a GPU tensor core multiplies two matrices in clear, concise technical terms.";
    var max_tokens: usize = 256;
    var max_context: u32 = 8192;
    var use_chat = true;
    var think = false;
    var use_spec = true;
    var draft_dir: ?[]const u8 = null;
    var dspark_conf: ?f32 = null;
    var cross_draft_dir: ?[]const u8 = null;
    var sp = samp_mod.SamplingParams{};
    var image_paths: std.ArrayList([]const u8) = .empty;
    defer image_paths.deinit(a);

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if ((std.mem.eql(u8, rest[i], "--prompt") or std.mem.eql(u8, rest[i], "-p")) and i + 1 < rest.len) {
            i += 1;
            prompt = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--image") or std.mem.eql(u8, rest[i], "-i")) and i + 1 < rest.len) {
            i += 1;
            try image_paths.append(a, rest[i]);
        } else if ((std.mem.eql(u8, rest[i], "--max-tokens") or std.mem.eql(u8, rest[i], "-m")) and i + 1 < rest.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, rest[i], 10);
        } else if ((std.mem.eql(u8, rest[i], "--draft") or std.mem.eql(u8, rest[i], "--drafter") or std.mem.eql(u8, rest[i], "-d")) and i + 1 < rest.len) {
            i += 1;
            draft_dir = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--dspark-confidence") and i + 1 < rest.len) {
            i += 1;
            dspark_conf = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--cross-draft") and i + 1 < rest.len) {
            i += 1;
            cross_draft_dir = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--temp") or std.mem.eql(u8, rest[i], "--temperature")) and i + 1 < rest.len) {
            i += 1;
            sp.temperature = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--top-p") and i + 1 < rest.len) {
            i += 1;
            sp.top_p = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--top-k") and i + 1 < rest.len) {
            i += 1;
            sp.top_k = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--min-p") and i + 1 < rest.len) {
            i += 1;
            sp.min_p = try std.fmt.parseFloat(f32, rest[i]);
        } else if (std.mem.eql(u8, rest[i], "--seed") and i + 1 < rest.len) {
            i += 1;
            sp.seed = try std.fmt.parseInt(u64, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--no-chat")) {
            use_chat = false;
        } else if (std.mem.eql(u8, rest[i], "--think")) {
            think = true;
        } else if (std.mem.eql(u8, rest[i], "--no-spec")) {
            use_spec = false;
        }
    }

    const t0 = nowMs();
    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = max_context, .capture_taps = (draft_dir != null and image_paths.items.len == 0) });
    defer m.deinit();

    if (image_paths.items.len > 0) {
        var ve = (try vision_mod.VisionEncoder.tryInit(a, ctx, model_dir)) orelse {
            std.debug.print("Error: model at '{s}' has no vision encoder weights.\n", .{model_dir});
            return 2;
        };
        defer ve.deinit();
        const load_ms = nowMs() - t0;

        const tv0 = nowMs();
        var vis_embs: std.ArrayList(u16) = .empty;
        defer vis_embs.deinit(a);
        var img_counts: std.ArrayList(u32) = .empty;
        defer img_counts.deinit(a);
        for (image_paths.items) |ip| {
            const enc_img = try ve.encodeImage(a, ip);
            defer enc_img.deinit(a);
            try vis_embs.appendSlice(a, enc_img.embs);
            try img_counts.append(a, enc_img.num_tokens);
        }
        const vis_ms = nowMs() - tv0;

        const prompt_ids = try vision_mod.buildMultimodalPrompt(a, &tok, ve.c, prompt, img_counts.items, use_chat, think);
        defer a.free(prompt_ids);
        if (prompt_ids.len >= m.max_context) {
            std.debug.print("Error: multimodal prompt ({d} tokens) exceeds --max-context ({d}). Increase --max-context.\n", .{ prompt_ids.len, m.max_context });
            return 2;
        }
        max_tokens = @min(max_tokens, @as(usize, m.max_context) - prompt_ids.len);

        var rng = samp_mod.Rng.init(sp.seed);
        const tp0 = nowMs();
        var next_tok = try m.prefillWithEmbeddings(prompt_ids, vis_embs.items, ve.c.image_token_id, 128);
        if (sp.temperature > 1e-6) next_tok = try m.sampleRow(0, sp, &rng);
        const pp_ms = nowMs() - tp0;

        var generated: usize = 0;
        const td0 = nowMs();
        while (generated < max_tokens) {
            if (m.c.isEos(next_tok)) break;
            writeStdout(tok.decodeToken(next_tok));
            generated += 1;
            if (generated >= max_tokens) break;
            if (sp.temperature > 1e-6) {
                _ = try m.stepWithLogits(next_tok);
                next_tok = try m.sampleRow(0, sp, &rng);
            } else {
                next_tok = try m.step(next_tok);
            }
        }
        const tg_ms = nowMs() - td0;
        writeStdout("\n");

        const pp_tps = @as(f64, @floatFromInt(prompt_ids.len)) / @max(pp_ms / 1e3, 1e-6);
        const tg_tps = if (generated > 1) @as(f64, @floatFromInt(generated - 1)) / @max(tg_ms / 1e3, 1e-6) else 0;
        std.debug.print("==========\nLoad: {d:.0} ms | Vision ({d} img, {d} tok): {d:.1} ms | Prompt: {d} tok ({d:.1} tok/s) | Generation: {d} tok ({d:.1} tok/s)\n", .{
            load_ms, image_paths.items.len, vis_embs.items.len / ve.c.out_hidden_size, vis_ms, prompt_ids.len, pp_tps, generated, tg_tps,
        });
        return 0;
    }

    const full_prompt = if (use_chat) try tok.formatChat(a, prompt, think) else try a.dupe(u8, prompt);
    defer a.free(full_prompt);
    const prompt_ids = try tok.encode(a, full_prompt);
    defer a.free(prompt_ids);
    if (prompt_ids.len == 0) {
        std.debug.print("Error: prompt encoded to 0 tokens.\n", .{});
        return 2;
    }
    if (prompt_ids.len >= m.max_context) {
        std.debug.print("Error: prompt ({d} tokens) exceeds --max-context ({d}). Increase --max-context.\n", .{ prompt_ids.len, m.max_context });
        return 2;
    }
    max_tokens = @min(max_tokens, @as(usize, m.max_context) - prompt_ids.len);

    if (cross_draft_dir) |cdir| {
        var dm = try Model.init(a, ctx, cdir, crossDraftOptions(m.max_context));
        defer dm.deinit();
        const load_ms = nowMs() - t0;
        var dec = try cross_mod.CrossModelDecoder.init(a, &m, &dm, 5);
        defer dec.deinit();
        const tp0 = nowMs();
        const stats = if (sp.temperature <= 1e-6)
            try dec.generate(prompt_ids, max_tokens, true, null, a, streamTokCb, &tok)
        else
            try dec.generateSampled(prompt_ids, max_tokens, true, sp, null, a, streamTokCb, &tok);
        const total_ms = nowMs() - tp0;
        writeStdout("\n");
        std.debug.print("==========\nLoad (target+cross-draft): {d:.0} ms | Prompt: {d} tok | Gen: {d} tok ({d:.1} tok/s, {d:.2} tok/rnd, {d}/{d} drafts accepted, temp={d:.2}, wall {d:.0} ms)\n", .{
            load_ms, prompt_ids.len, stats.tokens_generated, stats.tokPerSec(), stats.avgTokensPerRound(), stats.drafts_accepted, stats.drafts_proposed, sp.temperature, total_ms,
        });
        return 0;
    }

    if (draft_dir) |ddir| {
        if (m.c.arch == .ergo) {
            var dr = try ergo_dspark_mod.ErgoDspark.init(a, ctx, &m, ddir, .{ .confidence_threshold = dspark_conf });
            defer dr.deinit();
            const load_ms = nowMs() - t0;
            var dec = ergo_dspark_mod.ErgoDsparkDecoder.init(a, &dr);
            const tp0 = nowMs();
            const stats = if (sp.temperature <= 1e-6)
                try dec.generate(prompt_ids, max_tokens, true, null, a, streamTokCb, &tok)
            else
                try dec.generateSampled(prompt_ids, max_tokens, true, sp, null, a, streamTokCb, &tok);
            const total_ms = nowMs() - tp0;
            writeStdout("\n");
            std.debug.print("==========\nLoad (target+Ergo-dspark): {d:.0} ms | Prompt: {d} tok | Gen: {d} tok ({d:.1} tok/s, {d:.2} tok/rnd, {d}/{d} drafts accepted, temp={d:.2}, wall {d:.0} ms)\n", .{
                load_ms, prompt_ids.len, stats.tokens_generated, stats.tokPerSec(), stats.avgTokensPerRound(), stats.drafts_accepted, stats.drafts_proposed, sp.temperature, total_ms,
            });
            return 0;
        }
    }

    if (sp.temperature <= 1e-6) {
        if (draft_dir) |ddir| {
            var dr = try draft_mod.Drafter.init(a, ctx, &m, ddir);
            defer dr.deinit();
            const load_ms = nowMs() - t0;
            var dec = try draft_mod.HybridDFlashDecoder.init(a, &dr, 15);
            defer dec.deinit();
            const tp0 = nowMs();
            const stats = try dec.generate(prompt_ids, max_tokens, true, null, a, streamTokCb, &tok);
            const total_ms = nowMs() - tp0;
            writeStdout("\n");
            std.debug.print("==========\nLoad (target+DFlash2): {d:.0} ms | Prompt: {d} tok | Gen: {d} tok ({d:.1} tok/s, {d:.2} tok/rnd, {d}/{d} drafts accepted, wall {d:.0} ms)\n", .{
                load_ms, prompt_ids.len, stats.tokens_generated, stats.tokPerSec(), stats.avgTokensPerRound(), stats.drafts_accepted, stats.drafts_proposed, total_ms,
            });
            return 0;
        }
        const load_ms = nowMs() - t0;
        if (use_spec and m.c.arch != .nemotron_h and m.c.arch != .ergo) {
            var dec = try spec_mod.AdaptiveSpecDecoder.init(a, 127);
            defer dec.deinit();
            const tp0 = nowMs();
            const stats = try dec.generate(&m, prompt_ids, max_tokens, true, null, a, streamTokCb, &tok);
            const total_ms = nowMs() - tp0;
            writeStdout("\n");
            std.debug.print("==========\nLoad: {d:.0} ms | Prompt: {d} tok | Gen: {d} tok ({d:.1} tok/s, {d:.2} tok/rnd, {d}/{d} drafts accepted, wall {d:.0} ms)\n", .{
                load_ms, prompt_ids.len, stats.tokens_generated, stats.tokPerSec(), stats.avgTokensPerRound(), stats.drafts_accepted, stats.drafts_proposed, total_ms,
            });
            return 0;
        }
    }

    const load_ms = nowMs() - t0;
    var rng = samp_mod.Rng.init(sp.seed);

    const tp0 = nowMs();
    var next_tok = try m.prefill(prompt_ids, 128);
    if (sp.temperature > 1e-6) next_tok = try m.sampleRow(0, sp, &rng);
    const pp_ms = nowMs() - tp0;

    var generated: usize = 0;
    const td0 = nowMs();
    while (generated < max_tokens) {
        if (m.c.isEos(next_tok)) break;
        writeStdout(tok.decodeToken(next_tok));
        generated += 1;
        if (generated >= max_tokens) break;
        if (sp.temperature > 1e-6) {
            _ = try m.stepWithLogits(next_tok);
            next_tok = try m.sampleRow(0, sp, &rng);
        } else {
            next_tok = try m.step(next_tok);
        }
    }
    const tg_ms = nowMs() - td0;
    writeStdout("\n");

    const pp_tps = @as(f64, @floatFromInt(prompt_ids.len)) / (pp_ms / 1e3);
    const tg_tps = if (generated > 1) @as(f64, @floatFromInt(generated - 1)) / (tg_ms / 1e3) else 0;
    std.debug.print("==========\nLoad: {d:.0} ms | Prompt: {d} tok ({d:.1} tok/s) | Generation: {d} tok ({d:.1} tok/s, temp={d:.2}, top_p={d:.2}, top_k={d}, min_p={d:.2}, seed={d})\n", .{
        load_ms, prompt_ids.len, pp_tps, generated, tg_tps, sp.temperature, sp.top_p, sp.top_k, sp.min_p, sp.seed,
    });
    return 0;
}

pub fn readU32Json(a: std.mem.Allocator, path: []const u8) ![]u32 {
    const bytes = try st.mapFile(a, path);
    defer st.unmapFile(bytes);
    const parsed = try std.json.parseFromSlice([]u32, a, bytes, .{});
    defer parsed.deinit();
    return a.dupe(u32, parsed.value);
}

fn cmdServe(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var model_name: []const u8 = std.fs.path.basename(model_dir);
    var draft_dir: ?[]const u8 = null;
    var cross_draft_dir: ?[]const u8 = null;
    var max_streams: usize = 0;
    var max_context: u32 = 8192;
    var enable_prefix_cache: bool = true;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--host") and i + 1 < rest.len) {
            i += 1;
            host = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--port") or std.mem.eql(u8, rest[i], "-p")) and i + 1 < rest.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--name") and i + 1 < rest.len) {
            i += 1;
            model_name = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--draft") or std.mem.eql(u8, rest[i], "-d")) and i + 1 < rest.len) {
            i += 1;
            draft_dir = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--cross-draft") and i + 1 < rest.len) {
            i += 1;
            cross_draft_dir = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--max-streams") and i + 1 < rest.len) {
            i += 1;
            max_streams = @import("batch_host.zig").parseLimit(rest[i]) catch {
                std.debug.print("invalid --max-streams: expected auto, unlimited, 0 or a positive integer\n", .{});
                return 2;
            };
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--no-prefix-cache")) {
            enable_prefix_cache = false;
        }
    }

    const t0 = nowMs();
    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = max_context, .capture_taps = (draft_dir != null) });
    defer m.deinit();

    var dr: ?draft_mod.Drafter = null;
    var dr_dec: ?draft_mod.HybridDFlashDecoder = null;
    var cross_m: ?Model = null;
    var cross_dec: ?cross_mod.CrossModelDecoder = null;

    defer {
        if (dr_dec) |*x| x.deinit();
        if (dr) |*x| x.deinit();
        if (cross_dec) |*x| x.deinit();
        if (cross_m) |*x| x.deinit();
    }

    if (draft_dir) |dd| {
        dr = try draft_mod.Drafter.init(a, ctx, &m, dd);
        dr_dec = try draft_mod.HybridDFlashDecoder.init(a, &dr.?, 15);
    } else if (cross_draft_dir) |cd| {
        cross_m = try Model.init(a, ctx, cd, .{ .max_context = max_context });
        cross_dec = try cross_mod.CrossModelDecoder.init(a, &m, &cross_m.?, 5);
    }

    var ve = vision_mod.VisionEncoder.tryInit(a, ctx, model_dir) catch null;
    defer if (ve) |*v| v.deinit();

    std.debug.print("Loaded model on {s} in {d:.0} ms ({d:.1} MiB weights, vision={})\n", .{
        ctx.deviceName(), nowMs() - t0, @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0), ve != null,
    });

    const dd_ptr: ?*draft_mod.HybridDFlashDecoder = if (dr_dec) |*x| x else null;
    const cd_ptr: ?*cross_mod.CrossModelDecoder = if (cross_dec) |*x| x else null;
    const ve_ptr: ?*vision_mod.VisionEncoder = if (ve) |*v| v else null;
    var srv = try srv_mod.ServerEngine.initWithPrefixCache(a, ctx, &m, &tok, model_name, dd_ptr, cd_ptr, ve_ptr, max_streams, enable_prefix_cache);
    defer srv.deinit();
    try srv.serveHost(host, port);
    return 0;
}

test "cross draft: the drafter model gets the target's --max-context, not a fixed 8192" {
    for ([_]u32{ 2048, 8192, 32768, 131072 }) |n| {
        const opts = crossDraftOptions(n);
        try std.testing.expectEqual(n, opts.max_context);
        try std.testing.expectEqual(@as(u32, 128), opts.max_rows);
        try std.testing.expectEqual(false, opts.capture_taps);
    }
}
