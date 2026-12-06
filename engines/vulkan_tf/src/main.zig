// TensorFold vulkan_tf standalone bare-metal Vulkan LLM inference and benchmark CLI.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const samp_mod = @import("sampler.zig");
const bench_mod = @import("bench.zig");
const srv_mod = @import("server.zig");
const slots_mod = @import("server_slots.zig");
const drafter_mod = @import("drafter.zig");
const vision_mod = @import("vision.zig");
const conv_mod = @import("convert.zig");
const tfq3_conv = @import("tfq3_convert.zig");
const gguf = @import("gguf.zig");
const inkling2 = @import("inkling2.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;

pub const version_str = "0.1.0";

fn outPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [2048]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    os.writeStdout(s);
}

fn errPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [2048]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    os.writeStderr(s);
}

pub fn main(init: std.process.Init) !u8 {
    const a = std.heap.c_allocator;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    if (args.len < 2) {
        printUsage();
        return 2;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V") or std.mem.eql(u8, cmd, "version")) {
        outPrint("TensorFold vulkan_tf {s}\n", .{version_str});
        return 0;
    }
    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "help")) {
        printUsage();
        return 0;
    }

    if (std.mem.eql(u8, cmd, "info")) {
        return cmdInfo(a, args[2..]);
    }
    if (std.mem.eql(u8, cmd, "bench")) {
        return cmdBench(a, args[2..]);
    }
    if (std.mem.eql(u8, cmd, "convert")) {
        if (args.len < 4) {
            printUsage();
            return 2;
        }
        return cmdConvert(a, args[2], args[3], args[4..]);
    }

    if (args.len < 3) {
        printUsage();
        return 2;
    }
    const model_dir = args[2];
    const rest = args[3..];

    if (std.mem.eql(u8, cmd, "generate")) {
        return cmdGenerate(a, model_dir, rest);
    }
    if (std.mem.eql(u8, cmd, "model-bench")) {
        return cmdModelBench(a, model_dir, rest);
    }
    if (std.mem.eql(u8, cmd, "serve")) {
        return cmdServe(a, model_dir, rest);
    }

    printUsage();
    return 2;
}

fn printUsage() void {
    outPrint(
        \\TensorFold vulkan_tf {s} - Bare-Metal Vulkan 1.2-1.4 LLM Engine (Zero SDKs)
        \\
        \\Commands:
        \\  vulkan_tf info        [--device N]
        \\  vulkan_tf bench       [--isa] [--hw-interop] [--device N]
        \\  vulkan_tf convert     SRC DST [--format tfq3|affine] [--profile 3b|3.5b|4b|5b]
        \\                        [--bits N] [--group-size N] [--head-bits N]
        \\                        [--no-quantize-head | --keep-head-bf16] [--drop-vision] [--device N]
        \\  vulkan_tf generate    MODEL_DIR --prompt "..." [--max-tokens N] [--max-context N]
        \\                        [--draft DFLASH_DIR] [--dspark PATH] [--draft-depth N]
        \\                        [--image PATH] [--no-pack] [--tfq3]
        \\                        [--temp F] [--top-p F] [--top-k N] [--min-p F] [--seed N]
        \\                        [--no-chat] [--think] [--no-wmma] [--zero-copy] [--device N]
        \\  vulkan_tf model-bench MODEL_DIR [--prompt-len N] [--tokens N] [--warmup N]
        \\                        [--draft DFLASH_DIR] [--dspark PATH] [--draft-depth N]
        \\                        [--no-pack] [--tfq3]
        \\                        [--no-wmma] [--zero-copy] [--device N]
        \\  vulkan_tf serve       MODEL_DIR [--host 127.0.0.1] [--port 8080] [--name NAME]
        \\                        [--draft DFLASH_DIR] [--dspark PATH] [--draft-depth N]
        \\                        [--no-pack] [--tfq3] [--no-prefix-cache] [--slots N]
        \\                        [--prefix-cache-tokens N]
        \\                        [--max-context N] [--no-wmma] [--zero-copy] [--device N]
        \\  vulkan_tf --version | --help
        \\
    , .{version_str});
}

fn parseDeviceFlag(args: []const [:0]const u8) !?u32 {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--device") and i + 1 < args.len) {
            i += 1;
            return try std.fmt.parseInt(u32, args[i], 10);
        }
    }
    return null;
}

fn cmdInfo(a: std.mem.Allocator, rest: []const [:0]const u8) !u8 {
    const dev_idx = try parseDeviceFlag(rest);
    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();
    bench_mod.printDeviceInfo(&ctx);
    return 0;
}

fn cmdBench(a: std.mem.Allocator, rest: []const [:0]const u8) !u8 {
    var dump_isa = false;
    var hw_interop = false;
    var dev_idx: ?u32 = null;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--isa")) {
            dump_isa = true;
        } else if (std.mem.eql(u8, rest[i], "--hw-interop")) {
            hw_interop = true;
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }
    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();
    if (hw_interop) {
        return bench_mod.runHwInteropBench(a, &ctx, dump_isa);
    }
    return bench_mod.runBench(a, &ctx, dump_isa);
}

fn cmdConvert(a: std.mem.Allocator, src_dir: []const u8, dst_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var format: []const u8 = "";
    var profile: []const u8 = "";
    var bits_opt: ?u32 = null;
    var group_size: usize = 64;
    var head_bits: u32 = 0;
    var quantize_head = true;
    var keep_vision = true;
    var dev_idx: ?u32 = null;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--format") and i + 1 < rest.len) {
            i += 1;
            format = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--profile") and i + 1 < rest.len) {
            i += 1;
            profile = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--bits") and i + 1 < rest.len) {
            i += 1;
            bits_opt = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--group-size") and i + 1 < rest.len) {
            i += 1;
            group_size = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--head-bits") and i + 1 < rest.len) {
            i += 1;
            head_bits = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--no-quantize-head") or std.mem.eql(u8, rest[i], "--keep-head-bf16")) {
            quantize_head = false;
        } else if (std.mem.eql(u8, rest[i], "--drop-vision")) {
            keep_vision = false;
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }

    const use_tfq3 = std.mem.eql(u8, format, "tfq3") or (format.len == 0 and profile.len > 0);
    if (!use_tfq3 and format.len > 0 and !std.mem.eql(u8, format, "affine")) {
        errPrint("Error: unknown --format '{s}' (expected 'tfq3' or 'affine').\n", .{format});
        return 2;
    }

    if (use_tfq3) {
        var ctx = try gpu.Context.init(a, dev_idx);
        defer ctx.deinit();
        const b = bits_opt orelse 3;
        outPrint("Converting {s} -> {s} (format=tfq3, bits={d}, profile='{s}', head_bits={d}, quantize_head={}) on {s}...\n", .{
            src_dir, dst_dir, b, profile, head_bits, quantize_head, ctx.deviceName(),
        });
        const st = try tfq3_conv.convertToTfq3WithStats(a, &ctx, src_dir, dst_dir, .{
            .bits = b,
            .profile = profile,
            .head_bits = head_bits,
            .quantize_head = quantize_head,
            .keep_vision = keep_vision,
        });
        const mib: f64 = 1024.0 * 1024.0;
        outPrint("Done: {d} TFQ3 tensors + {d} residual tensors in {d} shard(s) | {d:.1} MiB -> {d:.1} MiB | mean_snr={d:.2} dB | {d:.0} ms\n", .{
            st.tensors_tfq3,
            st.tensors_residual,
            st.shards_written,
            @as(f64, @floatFromInt(st.bytes_in)) / mib,
            @as(f64, @floatFromInt(st.bytes_out)) / mib,
            st.mean_snr_db,
            st.elapsed_ms,
        });
        return 0;
    }

    const b: usize = bits_opt orelse 4;
    outPrint("Converting {s} -> {s} (format=affine, bits={d}, group_size={d})...\n", .{
        src_dir, dst_dir, b, group_size,
    });
    const st = try conv_mod.convertModel(a, src_dir, dst_dir, .{
        .bits = b,
        .group_size = group_size,
        .keep_vision = keep_vision,
    });
    const mib: f64 = 1024.0 * 1024.0;
    outPrint("Done: {d}/{d} tensors quantized ({d} output tensors) | {d:.1} MiB -> {d:.1} MiB | {d:.0} ms\n", .{
        st.tensors_quantized,
        st.tensors_in,
        st.tensors_out,
        @as(f64, @floatFromInt(st.bytes_in)) / mib,
        @as(f64, @floatFromInt(st.bytes_out)) / mib,
        st.elapsed_ms,
    });
    return 0;
}

fn streamTokCb(raw_ctx: ?*anyopaque, tok_id: u32) bool {
    const tok: *const Tokenizer = @ptrCast(@alignCast(raw_ctx.?));
    os.writeStdout(tok.decodeToken(tok_id));
    return true;
}

fn cmdGenerateGguf(
    a: std.mem.Allocator,
    model_path: []const u8,
    prompt: []const u8,
    max_tokens: u32,
    max_context: u32,
    use_chat: bool,
    think: bool,
    force_simd: bool,
    use_tfq3: bool,
    dspark_path: ?[]const u8,
    draft_depth: u32,
    sp: samp_mod.SamplingParams,
    images_len: usize,
    dev_idx: ?u32,
) !u8 {
    if (images_len > 0) {
        errPrint("Error: --image is not yet supported for GGUF models ('{s}').\n", .{model_path});
        return 2;
    }
    if (dspark_path != null and use_tfq3) {
        errPrint("Error: --dspark requires lossless QK4 weights and cannot be combined with --tfq3.\n", .{});
        return 2;
    }

    const t0 = os.nowMs();
    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();

    var tok = blk: {
        var gf = try gguf.GgufFile.open(a, model_path);
        defer gf.close();
        break :blk try Tokenizer.loadFromGguf(a, &gf);
    };
    defer tok.deinit();

    var m = try inkling2.Inkling2Model.initEx(a, &ctx, model_path, max_context, !force_simd, use_tfq3);
    defer m.deinit();

    var dspark_load_ms: f64 = 0.0;
    if (dspark_path) |dp| {
        const tdsp0 = os.nowMs();
        try m.attachDSpark(dp);
        dspark_load_ms = os.nowMs() - tdsp0;
    }
    const load_ms = os.nowMs() - t0;
    const ms = m.stats();

    const full_prompt = if (use_chat) try tok.formatChat(a, prompt, think) else try a.dupe(u8, prompt);
    defer a.free(full_prompt);
    const prompt_ids = try tok.encode(a, full_prompt);
    defer a.free(prompt_ids);
    if (prompt_ids.len == 0) {
        errPrint("Error: prompt encoded to 0 tokens.\n", .{});
        return 2;
    }
    if (prompt_ids.len >= ms.max_context) {
        errPrint("Error: prompt ({d} tokens) exceeds --max-context ({d}).\n", .{ prompt_ids.len, ms.max_context });
        return 2;
    }

    const max_toks: u32 = @intCast(@min(@as(usize, max_tokens), @as(usize, ms.max_context) -| prompt_ids.len));
    const has_penalties = (sp.repetition_penalty != 1.0 and sp.repetition_penalty > 0.0) or
        sp.frequency_penalty != 0.0 or sp.presence_penalty != 0.0;
    const is_greedy = (sp.temperature <= 1e-6) and !has_penalties;

    var rng = samp_mod.Rng.init(sp.seed);
    var recent: std.ArrayList(u32) = .empty;
    defer recent.deinit(a);
    if (has_penalties) try recent.appendSlice(a, prompt_ids);

    m.reset();
    const tp0 = os.nowMs();
    try m.prefill(prompt_ids, true);
    var next_tok: u32 = if (is_greedy)
        try m.argmaxNext()
    else
        try m.sampleNext(sp, &rng, if (has_penalties) recent.items else &.{});
    const prefill_ms = os.nowMs() - tp0;

    var generated: u32 = 0;
    var spec_steps: u64 = 0;
    var spec_drafted: u64 = 0;
    var spec_accepted: u64 = 0;
    var spec_emitted: u64 = 0;
    const td0 = os.nowMs();
    if (m.hasDSpark()) {
        if (generated < max_toks and next_tok != ms.eos_id) {
            os.writeStdout(tok.decodeToken(next_tok));
            if (has_penalties) try recent.append(a, next_tok);
            generated += 1;
            var cur_tok = next_tok;
            var step_buf: [8]u32 = undefined;
            while (generated < max_toks) {
                const rem: usize = @intCast(max_toks - generated);
                const slice = step_buf[0..@min(step_buf.len, rem)];
                const sr = if (is_greedy)
                    try m.forwardSpeculativeStep(cur_tok, draft_depth, slice)
                else
                    try m.forwardSpeculativeStepSampled(cur_tok, draft_depth, sp, &rng, if (has_penalties) recent.items else &.{}, slice);
                spec_steps += 1;
                spec_drafted += sr.drafted;
                spec_accepted += sr.accepted;
                spec_emitted += sr.count;
                var hit_eos = false;
                for (slice[0..sr.count]) |t| {
                    if (t == ms.eos_id) {
                        hit_eos = true;
                        break;
                    }
                    os.writeStdout(tok.decodeToken(t));
                    if (has_penalties) try recent.append(a, t);
                    generated += 1;
                    if (generated >= max_toks) break;
                }
                if (hit_eos or sr.count == 0) break;
                cur_tok = slice[sr.count - 1];
            }
        }
    } else {
        while (generated < max_toks) {
            if (next_tok == ms.eos_id) break;
            os.writeStdout(tok.decodeToken(next_tok));
            if (has_penalties) try recent.append(a, next_tok);
            generated += 1;
            if (generated >= max_toks) break;
            try m.decodeStep(next_tok, true);
            next_tok = if (is_greedy)
                try m.argmaxNext()
            else
                try m.sampleNext(sp, &rng, if (has_penalties) recent.items else &.{});
        }
    }
    const decode_ms = os.nowMs() - td0;

    os.writeStdout("\n");
    const pp_tps = if (prefill_ms > 0.0) @as(f64, @floatFromInt(prompt_ids.len)) / (prefill_ms / 1000.0) else 0.0;
    const decode_steps: u32 = if (generated > 1) generated - 1 else 0;
    const dec_tps = if (decode_steps > 0 and decode_ms > 0.0)
        @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
    else
        0.0;
    if (m.dsparkStats()) |ds| {
        const total_mib = @as(f64, @floatFromInt(ms.weight_bytes + ds.weight_bytes)) / (1024.0 * 1024.0);
        errPrint("==========\nDevice: {s} (arch=inkling2_loop, wmma={}, uma={}, tfq3={}, cache_hit={}, dspark=true, dspark_cache_hit={}, dspark_load={d:.0} ms, weights={d:.1} MiB)\nLoad: {d:.0} ms | Prompt: {d} tok ({d:.1} tok/s, {d:.1} ms) | Decode: {d} tok ({d:.1} tok/s, {d:.1} ms)\n", .{
            ctx.deviceName(),
            m.use_wmma,
            ctx.caps.is_uma,
            m.use_tfq3,
            ms.cache_hit,
            ds.cache_hit,
            dspark_load_ms,
            total_mib,
            load_ms,
            prompt_ids.len,
            pp_tps,
            prefill_ms,
            generated,
            dec_tps,
            decode_ms,
        });
        if (spec_steps > 0) {
            const avg_accept = @as(f64, @floatFromInt(spec_emitted)) / @as(f64, @floatFromInt(spec_steps));
            const accept_rate = if (spec_drafted > 0)
                100.0 * @as(f64, @floatFromInt(spec_accepted)) / @as(f64, @floatFromInt(spec_drafted))
            else
                0.0;
            const tag = if (m.hasDFlash2()) "DFlash2" else "DSpark";
            errPrint("{s}: avg_accept={d:.2}, accept_rate={d:.1}%, steps={d} (accepted={d}/{d}, draft_depth={d})\n", .{
                tag, avg_accept, accept_rate, spec_steps, spec_accepted, spec_drafted, draft_depth,
            });
        }
    } else {
        errPrint("==========\nDevice: {s} (arch=inkling2_loop, wmma={}, uma={}, tfq3={}, cache_hit={}, weights={d:.1} MiB)\nLoad: {d:.0} ms | Prompt: {d} tok ({d:.1} tok/s, {d:.1} ms) | Decode: {d} tok ({d:.1} tok/s, {d:.1} ms)\n", .{
            ctx.deviceName(),
            m.use_wmma,
            ctx.caps.is_uma,
            m.use_tfq3,
            ms.cache_hit,
            @as(f64, @floatFromInt(ms.weight_bytes)) / (1024.0 * 1024.0),
            load_ms,
            prompt_ids.len,
            pp_tps,
            prefill_ms,
            generated,
            dec_tps,
            decode_ms,
        });
    }
    return 0;
}

fn cmdModelBenchGguf(
    a: std.mem.Allocator,
    model_path: []const u8,
    prompt_len: usize,
    gen_tokens: usize,
    warmup: usize,
    force_simd: bool,
    use_tfq3: bool,
    dspark_path: ?[]const u8,
    draft_depth: u32,
    dev_idx: ?u32,
) !u8 {
    if (dspark_path != null and use_tfq3) {
        errPrint("Error: --dspark requires lossless QK4 weights and cannot be combined with --tfq3.\n", .{});
        return 2;
    }

    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();

    const eff_prompt = @max(@as(usize, 1), prompt_len);
    const max_ctx: u32 = @intCast(eff_prompt + @max(gen_tokens, warmup) + draft_depth + 256);

    const t_load0 = os.nowMs();
    var m = try inkling2.Inkling2Model.initEx(a, &ctx, model_path, max_ctx, !force_simd, use_tfq3);
    defer m.deinit();

    var dspark_load_ms: f64 = 0.0;
    if (dspark_path) |dp| {
        const tdsp0 = os.nowMs();
        try m.attachDSpark(dp);
        dspark_load_ms = os.nowMs() - tdsp0;
    }
    const load_ms = os.nowMs() - t_load0;
    const ms = m.stats();

    const prompt = try a.alloc(u32, eff_prompt);
    defer a.free(prompt);
    const vmax = @max(@as(usize, 1), @as(usize, ms.unpadded_vocab));
    for (prompt, 0..) |*t, idx| t.* = @intCast((idx * 131 + 42) % vmax);

    if (m.dsparkStats()) |ds| {
        outPrint("Device   : {s} (arch=inkling2_loop, wmma={}, uma={}, tfq3={}, cache_hit={}, dspark=true, dspark_cache_hit={}, dspark_load={d:.0} ms)\n", .{
            ctx.deviceName(), m.use_wmma, ctx.caps.is_uma, m.use_tfq3, ms.cache_hit, ds.cache_hit, dspark_load_ms,
        });
        outPrint("Weights  : {d:.1} MiB ({d:.1} MiB target + {d:.1} MiB dspark) loaded in {d:.0} ms\n", .{
            @as(f64, @floatFromInt(ms.weight_bytes + ds.weight_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(ms.weight_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(ds.weight_bytes)) / (1024.0 * 1024.0),
            load_ms,
        });
    } else {
        outPrint("Device   : {s} (arch=inkling2_loop, wmma={}, uma={}, tfq3={}, cache_hit={})\n", .{
            ctx.deviceName(), m.use_wmma, ctx.caps.is_uma, m.use_tfq3, ms.cache_hit,
        });
        outPrint("Weights  : {d:.1} MiB loaded in {d:.0} ms\n", .{
            @as(f64, @floatFromInt(ms.weight_bytes)) / (1024.0 * 1024.0),
            load_ms,
        });
    }

    // Warmup.
    try m.prefill(prompt, true);
    var tok = try m.argmaxNext();
    if (m.hasDSpark()) {
        var warm_gen: usize = 0;
        var step_buf: [8]u32 = undefined;
        while (warm_gen < warmup) {
            const rem = warmup - warm_gen;
            const slice = step_buf[0..@min(step_buf.len, rem)];
            const sr = try m.forwardSpeculativeStep(tok, draft_depth, slice);
            if (sr.count == 0) break;
            warm_gen += sr.count;
            tok = slice[sr.count - 1];
        }
    } else {
        for (0..warmup) |_| {
            try m.decodeStep(tok, true);
            tok = try m.argmaxNext();
        }
    }

    // Timed prefill and decode run.
    m.reset();
    const tp0 = os.nowMs();
    try m.prefill(prompt, true);
    tok = try m.argmaxNext();
    const pp_ms = os.nowMs() - tp0;

    const pp_tps = if (pp_ms > 0.0) @as(f64, @floatFromInt(eff_prompt)) / (pp_ms / 1000.0) else 0.0;
    outPrint("Prefill  : {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{ eff_prompt, pp_ms, pp_tps });

    if (m.hasDSpark()) {
        var dec_gen: usize = 0;
        var spec_steps: u64 = 0;
        var spec_drafted: u64 = 0;
        var spec_accepted: u64 = 0;
        var step_buf: [8]u32 = undefined;
        const td0 = os.nowMs();
        while (dec_gen < gen_tokens) {
            const rem = gen_tokens - dec_gen;
            const slice = step_buf[0..@min(step_buf.len, rem)];
            const sr = try m.forwardSpeculativeStep(tok, draft_depth, slice);
            if (sr.count == 0) break;
            spec_steps += 1;
            spec_drafted += sr.drafted;
            spec_accepted += sr.accepted;
            dec_gen += sr.count;
            tok = slice[sr.count - 1];
        }
        const tg_ms = os.nowMs() - td0;
        const tg_tps = if (tg_ms > 0.0) @as(f64, @floatFromInt(dec_gen)) / (tg_ms / 1000.0) else 0.0;
        const ms_per_tok = if (dec_gen > 0) tg_ms / @as(f64, @floatFromInt(dec_gen)) else 0.0;
        const avg_accept = if (spec_steps > 0)
            @as(f64, @floatFromInt(dec_gen)) / @as(f64, @floatFromInt(spec_steps))
        else
            0.0;
        const accept_rate = if (spec_drafted > 0)
            100.0 * @as(f64, @floatFromInt(spec_accepted)) / @as(f64, @floatFromInt(spec_drafted))
        else
            0.0;
        outPrint("Decode   : {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} ms/tok, avg_accept={d:.2}, accept_rate={d:.1}%, draft_depth={d}, steps={d}, last_tok={d})\n", .{
            dec_gen, tg_ms, tg_tps, ms_per_tok, avg_accept, accept_rate, draft_depth, spec_steps, tok,
        });
        return 0;
    }

    const td0 = os.nowMs();
    for (0..gen_tokens) |_| {
        try m.decodeStep(tok, true);
        tok = try m.argmaxNext();
    }
    const tg_ms = os.nowMs() - td0;

    const tg_tps = if (tg_ms > 0.0) @as(f64, @floatFromInt(gen_tokens)) / (tg_ms / 1000.0) else 0.0;
    const ms_per_tok = if (gen_tokens > 0) tg_ms / @as(f64, @floatFromInt(gen_tokens)) else 0.0;

    outPrint("Decode   : {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} ms/tok, last_tok={d})\n", .{
        gen_tokens, tg_ms, tg_tps, ms_per_tok, tok,
    });
    return 0;
}

fn cmdGenerate(a: std.mem.Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var prompt: []const u8 = "Explain how a GPU computes a matrix multiplication in clear, concise technical terms.";
    var max_tokens: u32 = 256;
    var max_context: u32 = 8192;
    var use_chat = true;
    var think = false;
    var force_simd = false;
    var force_zero_copy = false;
    var no_pack = false;
    var use_tfq3 = false;
    var draft_dir: ?[]const u8 = null;
    var dspark_path: ?[]const u8 = null;
    var draft_depth: u32 = 7;
    var dev_idx: ?u32 = null;
    var sp = samp_mod.SamplingParams{};
    var images: std.ArrayList([]const u8) = .empty;
    defer images.deinit(a);

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if ((std.mem.eql(u8, rest[i], "--prompt") or std.mem.eql(u8, rest[i], "-p")) and i + 1 < rest.len) {
            i += 1;
            prompt = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--max-tokens") or std.mem.eql(u8, rest[i], "-m")) and i + 1 < rest.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            max_context = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--draft") and i + 1 < rest.len) {
            i += 1;
            draft_dir = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--dspark") or std.mem.eql(u8, rest[i], "--dflash2")) and i + 1 < rest.len) {
            i += 1;
            dspark_path = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--draft-depth") and i + 1 < rest.len) {
            i += 1;
            draft_depth = std.math.clamp(try std.fmt.parseInt(u32, rest[i], 10), 1, 7);
        } else if (std.mem.eql(u8, rest[i], "--image") and i + 1 < rest.len) {
            i += 1;
            try images.append(a, rest[i]);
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
        } else if (std.mem.eql(u8, rest[i], "--no-wmma")) {
            force_simd = true;
        } else if (std.mem.eql(u8, rest[i], "--zero-copy")) {
            force_zero_copy = true;
        } else if (std.mem.eql(u8, rest[i], "--no-pack")) {
            no_pack = true;
        } else if (std.mem.eql(u8, rest[i], "--tfq3")) {
            use_tfq3 = true;
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }

    if (gguf.isInkling2File(a, model_dir)) {
        return cmdGenerateGguf(a, model_dir, prompt, max_tokens, max_context, use_chat, think, force_simd, use_tfq3, dspark_path, draft_depth, sp, images.items.len, dev_idx);
    }

    const t0 = os.nowMs();
    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();

    var tok = try Tokenizer.loadAuto(a, model_dir);
    defer tok.deinit();

    var m = try Model.init(a, &ctx, model_dir, .{
        .max_context = max_context,
        .force_simd = force_simd,
        .force_zero_copy = force_zero_copy,
        .no_pack = no_pack,
    });
    defer m.deinit();

    var drafter_opt: ?drafter_mod.DFlashDrafter = null;
    defer if (drafter_opt) |*d| d.deinit();
    var runner_opt: ?drafter_mod.DFlashRunner = null;
    defer if (runner_opt) |*r| r.deinit();
    if (draft_dir) |ddir| {
        drafter_opt = try drafter_mod.DFlashDrafter.init(a, &ctx, &m, ddir);
        runner_opt = try drafter_mod.DFlashRunner.init(a, &drafter_opt.?);
    }

    var vis_opt: ?vision_mod.VisionEncoder = null;
    defer if (vis_opt) |*v| v.deinit();
    if (images.items.len > 0) {
        if (!gguf.isGgufPath(model_dir)) {
            vis_opt = try vision_mod.VisionEncoder.tryInit(a, &ctx, model_dir);
        }
        if (vis_opt == null) {
            errPrint("Error: --image supplied, but model '{s}' does not contain a vision encoder.\n", .{model_dir});
            return 2;
        }
    }
    const load_ms = os.nowMs() - t0;

    var stats: model_mod.GenStats = .{};
    if (images.items.len > 0) {
        const vis = &vis_opt.?;
        var all_embs: std.ArrayList(f32) = .empty;
        defer all_embs.deinit(a);
        var img_counts: std.ArrayList(u32) = .empty;
        defer img_counts.deinit(a);
        for (images.items) |img_path| {
            var enc = try vis.encodeImage(a, img_path);
            defer enc.deinit(a);
            try all_embs.appendSlice(a, enc.embs);
            try img_counts.append(a, enc.num_tokens);
        }
        const prompt_ids = try vision_mod.buildMultimodalPrompt(a, &tok, vis.c, prompt, img_counts.items, use_chat, think);
        defer a.free(prompt_ids);
        if (prompt_ids.len >= m.max_context) {
            errPrint("Error: multimodal prompt ({d} tokens) exceeds --max-context ({d}).\n", .{ prompt_ids.len, m.max_context });
            return 2;
        }
        try m.reset();
        const tp0 = os.nowMs();
        const first_tok = try m.prefillWithEmbeddings(prompt_ids, all_embs.items, vis.c.image_token_id);
        const pp_ms = os.nowMs() - tp0;
        stats = try m.generateFromFirstToken(prompt_ids, first_tok, 0, pp_ms, .{
            .max_tokens = max_tokens,
            .sampling = sp,
            .stop_on_eos = true,
        }, streamTokCb, &tok, null);
    } else {
        const full_prompt = if (use_chat) try tok.formatChat(a, prompt, think) else try a.dupe(u8, prompt);
        defer a.free(full_prompt);
        const prompt_ids = try tok.encode(a, full_prompt);
        defer a.free(prompt_ids);
        if (prompt_ids.len == 0) {
            errPrint("Error: prompt encoded to 0 tokens.\n", .{});
            return 2;
        }
        if (prompt_ids.len >= m.max_context) {
            errPrint("Error: prompt ({d} tokens) exceeds --max-context ({d}).\n", .{ prompt_ids.len, m.max_context });
            return 2;
        }

        const is_greedy = (sp.temperature <= 1e-6);
        if (runner_opt != null and is_greedy) {
            stats = try runner_opt.?.generateModel(prompt_ids, max_tokens, true, streamTokCb, &tok);
        } else {
            stats = try m.generate(prompt_ids, .{
                .max_tokens = max_tokens,
                .sampling = sp,
                .stop_on_eos = true,
            }, streamTokCb, &tok);
        }
    }

    os.writeStdout("\n");
    const pp_tps = if (stats.prefill_ms > 0.0) @as(f64, @floatFromInt(stats.prompt_tokens)) / (stats.prefill_ms / 1000.0) else 0.0;
    errPrint("==========\nDevice: {s} (arch={s}, wmma={}, uma={}, qk4={d}, tfq3={}, weights={d:.1} MiB, zero_copy={d:.1} MiB)\nLoad: {d:.0} ms | Prompt: {d} tok ({d:.1} tok/s, {d:.1} ms) | Decode: {d} tok ({d:.1} tok/s, {d:.1} ms)\n", .{
        ctx.deviceName(),
        @tagName(m.c.arch),
        m.use_wmma,
        ctx.caps.is_uma,
        m.w.qk4_packed_tensors,
        m.w.tfq3_tensors > 0,
        @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(m.w.zero_copy_bytes)) / (1024.0 * 1024.0),
        load_ms,
        stats.prompt_tokens,
        pp_tps,
        stats.prefill_ms,
        stats.completion_tokens,
        stats.tok_per_sec,
        stats.decode_ms,
    });
    if (stats.drafts_proposed > 0) {
        const acc_pct = 100.0 * @as(f64, @floatFromInt(stats.drafts_accepted)) / @as(f64, @floatFromInt(stats.drafts_proposed));
        const tpr = if (stats.rounds > 0) @as(f64, @floatFromInt(stats.completion_tokens)) / @as(f64, @floatFromInt(stats.rounds)) else 0.0;
        errPrint("Speculative DFlash2: {d} rounds | accepted={d}/{d} ({d:.1}%) | {d:.2} tok/round\n", .{
            stats.rounds, stats.drafts_accepted, stats.drafts_proposed, acc_pct, tpr,
        });
    }
    return 0;
}

fn cmdModelBench(a: std.mem.Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var prompt_len: usize = 128;
    var gen_tokens: usize = 128;
    var warmup: usize = 8;
    var force_simd = false;
    var force_zero_copy = false;
    var no_pack = false;
    var use_tfq3 = false;
    var draft_dir: ?[]const u8 = null;
    var dspark_path: ?[]const u8 = null;
    var draft_depth: u32 = 7;
    var dev_idx: ?u32 = null;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--prompt-len") and i + 1 < rest.len) {
            i += 1;
            prompt_len = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--tokens") and i + 1 < rest.len) {
            i += 1;
            gen_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--warmup") and i + 1 < rest.len) {
            i += 1;
            warmup = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--draft") and i + 1 < rest.len) {
            i += 1;
            draft_dir = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--dspark") or std.mem.eql(u8, rest[i], "--dflash2")) and i + 1 < rest.len) {
            i += 1;
            dspark_path = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--draft-depth") and i + 1 < rest.len) {
            i += 1;
            draft_depth = std.math.clamp(try std.fmt.parseInt(u32, rest[i], 10), 1, 7);
        } else if (std.mem.eql(u8, rest[i], "--no-wmma")) {
            force_simd = true;
        } else if (std.mem.eql(u8, rest[i], "--zero-copy")) {
            force_zero_copy = true;
        } else if (std.mem.eql(u8, rest[i], "--no-pack")) {
            no_pack = true;
        } else if (std.mem.eql(u8, rest[i], "--tfq3")) {
            use_tfq3 = true;
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }

    if (gguf.isInkling2File(a, model_dir)) {
        return cmdModelBenchGguf(a, model_dir, prompt_len, gen_tokens, warmup, force_simd, use_tfq3, dspark_path, draft_depth, dev_idx);
    }

    var ctx = try gpu.Context.init(a, dev_idx);
    defer ctx.deinit();

    const t_load0 = os.nowMs();
    var m = try Model.init(a, &ctx, model_dir, .{
        .max_context = @intCast(prompt_len + gen_tokens + 256),
        .force_simd = force_simd,
        .force_zero_copy = force_zero_copy,
        .no_pack = no_pack,
    });
    defer m.deinit();

    var drafter_opt: ?drafter_mod.DFlashDrafter = null;
    defer if (drafter_opt) |*d| d.deinit();
    var runner_opt: ?drafter_mod.DFlashRunner = null;
    defer if (runner_opt) |*r| r.deinit();
    if (draft_dir) |ddir| {
        drafter_opt = try drafter_mod.DFlashDrafter.init(a, &ctx, &m, ddir);
        runner_opt = try drafter_mod.DFlashRunner.init(a, &drafter_opt.?);
    }
    const load_ms = os.nowMs() - t_load0;

    const prompt = try a.alloc(u32, prompt_len);
    defer a.free(prompt);
    const vmax = @max(@as(usize, 1), m.c.vocab_size);
    for (prompt, 0..) |*t, idx| t.* = @intCast((idx * 131 + 42) % vmax);

    outPrint("Device   : {s} (arch={s}, wmma={}, uma={}, qk4={d}, tfq3={})\n", .{
        ctx.deviceName(), @tagName(m.c.arch), m.use_wmma, ctx.caps.is_uma, m.w.qk4_packed_tensors, m.w.tfq3_tensors > 0,
    });
    outPrint("Weights  : {d:.1} MiB ({d:.1} MiB zero-copy) loaded in {d:.0} ms\n", .{
        @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(m.w.zero_copy_bytes)) / (1024.0 * 1024.0),
        load_ms,
    });

    if (runner_opt) |*runner| {
        _ = try runner.generateModel(prompt, @min(warmup, gen_tokens), false, null, null);
        const st = try runner.generateModel(prompt, gen_tokens, false, null, null);
        const pp_tps = if (st.prefill_ms > 0.0) @as(f64, @floatFromInt(prompt_len)) / (st.prefill_ms / 1000.0) else 0.0;
        const acc = if (st.drafts_proposed > 0) 100.0 * @as(f64, @floatFromInt(st.drafts_accepted)) / @as(f64, @floatFromInt(st.drafts_proposed)) else 0.0;
        const tpr = if (st.rounds > 0) @as(f64, @floatFromInt(st.completion_tokens)) / @as(f64, @floatFromInt(st.rounds)) else 0.0;
        outPrint("Prefill  : {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{ prompt_len, st.prefill_ms, pp_tps });
        outPrint("SpecDec  : {d} tok in {d:.2} ms ({d:.1} tok/s, {d} rounds, accept={d:.1}%, {d:.2} tok/round)\n", .{
            st.completion_tokens, st.decode_ms, st.tok_per_sec, st.rounds, acc, tpr,
        });
        return 0;
    }

    // Warmup.
    var tok = try m.prefill(prompt);
    for (0..warmup) |_| tok = try m.step(tok);

    // Timed prefill + decode run.
    try m.reset();
    const tp0 = os.nowMs();
    tok = try m.prefill(prompt);
    const pp_ms = os.nowMs() - tp0;

    const td0 = os.nowMs();
    for (0..gen_tokens) |_| tok = try m.step(tok);
    const tg_ms = os.nowMs() - td0;

    const pp_tps = if (pp_ms > 0.0) @as(f64, @floatFromInt(prompt_len)) / (pp_ms / 1000.0) else 0.0;
    const tg_tps = if (tg_ms > 0.0) @as(f64, @floatFromInt(gen_tokens)) / (tg_ms / 1000.0) else 0.0;
    const ms_per_tok = if (gen_tokens > 0) tg_ms / @as(f64, @floatFromInt(gen_tokens)) else 0.0;

    outPrint("Prefill  : {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{ prompt_len, pp_ms, pp_tps });
    outPrint("Decode   : {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} ms/tok, last_tok={d})\n", .{
        gen_tokens, tg_ms, tg_tps, ms_per_tok, tok,
    });
    return 0;
}

pub const ServeFlags = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    name: []const u8 = "tensorfold-vulkan",
    max_context: u32 = 8192,
    force_simd: bool = false,
    force_zero_copy: bool = false,
    no_pack: bool = false,
    use_tfq3: bool = false,
    enable_prefix_cache: bool = true,
    draft_dir: ?[]const u8 = null,
    dspark_path: ?[]const u8 = null,
    draft_depth: u32 = 7,
    dev_idx: ?u32 = null,
    slots: u32 = 1,
    prefix_cache_tokens: u32 = 0,
};

pub fn parseServeFlags(rest: []const [:0]const u8) !ServeFlags {
    var flags = ServeFlags{};
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--host") and i + 1 < rest.len) {
            i += 1;
            flags.host = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--port") and i + 1 < rest.len) {
            i += 1;
            flags.port = try std.fmt.parseInt(u16, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--name") and i + 1 < rest.len) {
            i += 1;
            flags.name = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--max-context") and i + 1 < rest.len) {
            i += 1;
            flags.max_context = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--draft") and i + 1 < rest.len) {
            i += 1;
            flags.draft_dir = rest[i];
        } else if ((std.mem.eql(u8, rest[i], "--dspark") or std.mem.eql(u8, rest[i], "--dflash2")) and i + 1 < rest.len) {
            i += 1;
            flags.dspark_path = rest[i];
        } else if (std.mem.eql(u8, rest[i], "--draft-depth") and i + 1 < rest.len) {
            i += 1;
            flags.draft_depth = std.math.clamp(try std.fmt.parseInt(u32, rest[i], 10), 1, 7);
        } else if (std.mem.eql(u8, rest[i], "--no-wmma")) {
            flags.force_simd = true;
        } else if (std.mem.eql(u8, rest[i], "--zero-copy")) {
            flags.force_zero_copy = true;
        } else if (std.mem.eql(u8, rest[i], "--no-pack")) {
            flags.no_pack = true;
        } else if (std.mem.eql(u8, rest[i], "--tfq3")) {
            flags.use_tfq3 = true;
        } else if (std.mem.eql(u8, rest[i], "--no-prefix-cache")) {
            flags.enable_prefix_cache = false;
        } else if (std.mem.eql(u8, rest[i], "--device") and i + 1 < rest.len) {
            i += 1;
            flags.dev_idx = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--slots") and i + 1 < rest.len) {
            i += 1;
            flags.slots = std.math.clamp(try std.fmt.parseInt(u32, rest[i], 10), 1, 16);
        } else if (std.mem.eql(u8, rest[i], "--prefix-cache-tokens") and i + 1 < rest.len) {
            i += 1;
            flags.prefix_cache_tokens = try std.fmt.parseInt(u32, rest[i], 10);
        }
    }
    return flags;
}

fn cmdServeGguf(a: std.mem.Allocator, model_path: []const u8, flags: ServeFlags) !u8 {
    if (flags.dspark_path != null and flags.use_tfq3) {
        errPrint("Error: --dspark requires lossless QK4 weights and cannot be combined with --tfq3.\n", .{});
        return 2;
    }

    var ctx = try gpu.Context.init(a, flags.dev_idx);
    defer ctx.deinit();

    var tok = blk: {
        var gf = try gguf.GgufFile.open(a, model_path);
        defer gf.close();
        break :blk try Tokenizer.loadFromGguf(a, &gf);
    };
    defer tok.deinit();

    var m = try inkling2.Inkling2Model.initEx(a, &ctx, model_path, flags.max_context, !flags.force_simd, flags.use_tfq3);
    defer m.deinit();

    if (flags.dspark_path) |dp| {
        try m.attachDSpark(dp);
    }

    var srv = srv_mod.ServerEngine.initInkling2(a, &ctx, &m, &tok, flags.name, flags.draft_depth);
    srv.enable_prefix_cache = flags.enable_prefix_cache;
    if (flags.prefix_cache_tokens > 0) srv.ink2_snaps.max_tokens = flags.prefix_cache_tokens;
    defer srv.deinit();
    if (flags.slots > 1) {
        srv.initSlots(flags.slots) catch {
            errPrint("Error: --slots requires the Inkling-2 backend.\n", .{});
            return 2;
        };
        const heap = gpu.deviceLocalHeapBytes(&ctx.mem_props);
        const per_slot = slots_mod.slotContextBytes(&m);
        // On the paged path every slot's global KV is backed lazily from the
        // same pool, so each slot can grow to a full private context. On the
        // plain path the live context is already allocated once.
        const live_allocated: u64 = if (m.global_pages == null) 1 else 0;
        const required = ctx.device_bytes_allocated + per_slot * (flags.slots - live_allocated);
        if (required > heap) {
            errPrint("Error: --slots {d} with --max-context {d} requires ~{d} MiB of device memory ({d} MiB allocated + {d} x ~{d} MiB slot context); the device-local heap provides {d} MiB ({d} MiB free).\n", .{
                flags.slots,
                flags.max_context,
                required / (1024 * 1024),
                ctx.device_bytes_allocated / (1024 * 1024),
                flags.slots - live_allocated,
                per_slot / (1024 * 1024),
                heap / (1024 * 1024),
                (heap -| ctx.device_bytes_allocated) / (1024 * 1024),
            });
            return 2;
        }
        if (m.global_pages == null) {
            errPrint("[SLOTS] note: VULKAN_TF_INK2_PAGED_KV=1 is the supported path for --slots > 1 (copy-on-write slot switches).\n", .{});
        }
    }
    try srv.serveHost(flags.host, flags.port);
    return 0;
}

fn cmdServe(a: std.mem.Allocator, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    const flags = try parseServeFlags(rest);
    if (gguf.isInkling2File(a, model_dir)) {
        return cmdServeGguf(a, model_dir, flags);
    }
    if (flags.slots > 1) {
        errPrint("Error: --slots requires the Inkling-2 backend.\n", .{});
        return 2;
    }

    var ctx = try gpu.Context.init(a, flags.dev_idx);
    defer ctx.deinit();

    var tok = try Tokenizer.loadAuto(a, model_dir);
    defer tok.deinit();

    var m = try Model.init(a, &ctx, model_dir, .{
        .max_context = flags.max_context,
        .force_simd = flags.force_simd,
        .force_zero_copy = flags.force_zero_copy,
        .no_pack = flags.no_pack,
    });
    defer m.deinit();

    var drafter_opt: ?drafter_mod.DFlashDrafter = null;
    defer if (drafter_opt) |*d| d.deinit();
    if (flags.draft_dir) |ddir| {
        drafter_opt = try drafter_mod.DFlashDrafter.init(a, &ctx, &m, ddir);
    }

    var vis_opt = if (!gguf.isGgufPath(model_dir))
        (vision_mod.VisionEncoder.tryInit(a, &ctx, model_dir) catch null)
    else
        null;
    defer if (vis_opt) |*v| v.deinit();

    var srv = srv_mod.ServerEngine.initEx(a, &ctx, &m, &tok, flags.name, .{
        .drafter = if (drafter_opt) |*d| d else null,
        .vision = if (vis_opt) |*v| v else null,
        .enable_prefix_cache = flags.enable_prefix_cache,
    });
    defer srv.deinit();
    try srv.serveHost(flags.host, flags.port);
    return 0;
}

test "serve cli flags and inkling2 gguf path detection" {
    const def = try parseServeFlags(&.{});
    try std.testing.expectEqualStrings("127.0.0.1", def.host);
    try std.testing.expectEqual(@as(u16, 8080), def.port);
    try std.testing.expectEqual(@as(u32, 7), def.draft_depth);
    try std.testing.expectEqual(false, def.use_tfq3);
    try std.testing.expectEqual(@as(?[]const u8, null), def.dspark_path);
    try std.testing.expectEqual(true, def.enable_prefix_cache);

    const custom_args = [_][:0]const u8{
        "--host",
        "0.0.0.0",
        "--port",
        "9090",
        "--name",
        "inkling2-prime",
        "--max-context",
        "4096",
        "--dspark",
        "/models/mtp.safetensors",
        "--draft-depth",
        "5",
        "--tfq3",
        "--no-prefix-cache",
        "--no-wmma",
        "--device",
        "1",
        "--slots",
        "4",
        "--prefix-cache-tokens",
        "131072",
    };
    const custom = try parseServeFlags(&custom_args);
    try std.testing.expectEqualStrings("0.0.0.0", custom.host);
    try std.testing.expectEqual(@as(u16, 9090), custom.port);
    try std.testing.expectEqualStrings("inkling2-prime", custom.name);
    try std.testing.expectEqual(@as(u32, 4096), custom.max_context);
    try std.testing.expectEqualStrings("/models/mtp.safetensors", custom.dspark_path.?);
    try std.testing.expectEqual(@as(u32, 5), custom.draft_depth);
    try std.testing.expect(custom.use_tfq3);
    try std.testing.expect(!custom.enable_prefix_cache);
    try std.testing.expect(custom.force_simd);
    try std.testing.expectEqual(@as(?u32, 1), custom.dev_idx);
    try std.testing.expectEqual(@as(u32, 4), custom.slots);
    try std.testing.expectEqual(@as(u32, 131072), custom.prefix_cache_tokens);
    try std.testing.expectEqual(@as(u32, 1), (try parseServeFlags(&.{})).slots);

    const low_args = [_][:0]const u8{ "--draft-depth", "0" };
    try std.testing.expectEqual(@as(u32, 1), (try parseServeFlags(&low_args)).draft_depth);
    const high_args = [_][:0]const u8{ "--draft-depth", "12" };
    try std.testing.expectEqual(@as(u32, 7), (try parseServeFlags(&high_args)).draft_depth);

    try std.testing.expect(gguf.isGgufPath("Inkling-2-Mini.gguf"));
    try std.testing.expect(gguf.isGgufPath("/tmp/Inkling-2-Mini-Prime.GGUF"));
    try std.testing.expect(!gguf.isGgufPath("/tmp/Qwen3-8B"));
    try std.testing.expect(!gguf.isGgufPath("gguf"));
}

test "gguf routing distinguishes inkling2_loop from standard models" {
    const Helper = struct {
        fn appendInt(a: std.mem.Allocator, buf: *std.ArrayList(u8), comptime T: type, val: T) !void {
            var tmp: [@sizeOf(T)]u8 = undefined;
            std.mem.writeInt(T, &tmp, val, .little);
            try buf.appendSlice(a, &tmp);
        }

        fn appendStr(a: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
            try appendInt(a, buf, u64, s.len);
            try buf.appendSlice(a, s);
        }

        fn writeArchGguf(a: std.mem.Allocator, path: []const u8, arch: []const u8) !void {
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(a);
            try buf.appendSlice(a, "GGUF");
            try appendInt(a, &buf, u32, 3);
            try appendInt(a, &buf, u64, 0);
            try appendInt(a, &buf, u64, 1);
            try appendStr(a, &buf, "general.architecture");
            try appendInt(a, &buf, u32, 8);
            try appendStr(a, &buf, arch);
            while (buf.items.len % 32 != 0) try buf.append(a, 0);
            try os.writeFile(a, path, buf.items);
        }

        fn deleteFile(a: std.mem.Allocator, path: []const u8) void {
            const z = a.dupeSentinel(u8, path, 0) catch return;
            defer a.free(z);
            if (comptime @import("builtin").os.tag == .windows) {
                const win = struct {
                    extern "kernel32" fn DeleteFileA([*:0]const u8) callconv(.winapi) i32;
                };
                _ = win.DeleteFileA(z.ptr);
            } else {
                const posix = struct {
                    extern "c" fn unlink([*:0]const u8) c_int;
                };
                _ = posix.unlink(z.ptr);
            }
        }
    };

    const a = std.testing.allocator;
    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);

    const ink2_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_main_test_inkling2.gguf" });
    defer a.free(ink2_path);
    defer Helper.deleteFile(a, ink2_path);

    const llama_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_main_test_llama.gguf" });
    defer a.free(llama_path);
    defer Helper.deleteFile(a, llama_path);

    const qwen2_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_main_test_qwen2.gguf" });
    defer a.free(qwen2_path);
    defer Helper.deleteFile(a, qwen2_path);

    try Helper.writeArchGguf(a, ink2_path, "inkling2_loop");
    try Helper.writeArchGguf(a, llama_path, "llama");
    try Helper.writeArchGguf(a, qwen2_path, "qwen2");

    try std.testing.expect(gguf.isGgufPath(ink2_path));
    try std.testing.expect(gguf.isInkling2File(a, ink2_path));

    try std.testing.expect(gguf.isGgufPath(llama_path));
    try std.testing.expect(!gguf.isInkling2File(a, llama_path));

    try std.testing.expect(gguf.isGgufPath(qwen2_path));
    try std.testing.expect(!gguf.isInkling2File(a, qwen2_path));

    try Helper.writeArchGguf(a, ink2_path, "inkling2");
    try std.testing.expect(gguf.isInkling2File(a, ink2_path));
}
