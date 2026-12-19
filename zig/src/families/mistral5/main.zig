//! tf-mistral5: Native Zero-Python CUDA inference engine for Mistral 5 NemoChonk (Nano 95B & Flash 422B).
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const tekken_mod = @import("tekken.zig");
const st = @import("safetensors.zig");
const kernels_mod = @import("kernels.zig");
const weights_mod = @import("weights.zig");
const engine_mod = @import("engine.zig");
const server_mod = @import("server.zig");
const residency_mod = @import("residency.zig");
const emap = @import("expert_map.zig");
const Allocator = std.mem.Allocator;

const usage =
    \\usage:
    \\  tf-mistral5 tekken-test --model DIR --fixtures FILE
    \\  tf-mistral5 parity      --model DIR --fixtures-dir DIR [--quant bf16|lossless|mxfp8-full] [--mtp 0|3] [--no-graphs]
    \\  tf-mistral5 generate    --model DIR --prompt TEXT [--max-tokens 128] [--quant lossless|mxfp8-full] [--mtp 0|3]
    \\  tf-mistral5 bench       --model DIR [--prompt TEXT] [--max-tokens 128] [--reps 3] [--quant lossless|mxfp8-full] [--mtp 0|3] [--verify-mtp]
    \\
;

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + @as(i128, ts.nsec);
}

fn loadF32File(gpa: Allocator, path: []const u8) ![]f32 {
    const raw = try config.readFileAlloc(gpa, path);
    if (raw.len % 4 != 0) {
        gpa.free(raw);
        return error.InvalidF32File;
    }
    const n = raw.len / 4;
    const out = try gpa.alloc(f32, n);
    @memcpy(std.mem.sliceAsBytes(out), raw);
    gpa.free(raw);
    return out;
}

fn compareTensors(name: []const u8, got: []const f32, ref: []const f32) void {
    const n = @min(got.len, ref.len);
    var dot: f64 = 0;
    var n_got: f64 = 0;
    var n_ref: f64 = 0;
    var max_abs: f64 = 0;
    var sum_abs: f64 = 0;
    for (0..n) |i| {
        const g: f64 = got[i];
        const r: f64 = ref[i];
        dot += g * r;
        n_got += g * g;
        n_ref += r * r;
        const d = @abs(g - r);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    const cos = if (n_got > 0 and n_ref > 0) dot / (@sqrt(n_got) * @sqrt(n_ref)) else 0.0;
    const mean_abs = sum_abs / @as(f64, @floatFromInt(n));
    std.debug.print(
        "  [PARITY] {s:20} len={d:6} cos={d:.6} max_abs={d:.5} mean_abs={d:.6} got[0..3]=({d:.4},{d:.4},{d:.4}) ref[0..3]=({d:.4},{d:.4},{d:.4})\n",
        .{ name, n, cos, max_abs, mean_abs, got[0], got[1], got[2], ref[0], ref[1], ref[2] },
    );
}

fn cmdTekkenTest(gpa: Allocator, model_dir: []const u8, fixtures_path: []const u8) !u8 {
    var tok = try tekken_mod.Tekken.load(gpa, model_dir);
    defer tok.deinit();
    const raw = try config.readFileAlloc(gpa, fixtures_path);
    defer gpa.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    var all_ok = true;
    for (parsed.value.object.get("cases").?.array.items) |cval| {
        const obj = cval.object;
        const name = obj.get("name").?.string;
        const text = obj.get("text").?.string;
        const expected_arr = obj.get("ids").?.array.items;
        const got = try tok.encode(text, true);
        defer gpa.free(got);
        var ok = (got.len == expected_arr.len);
        if (ok) {
            for (got, 0..) |g, i| {
                if (g != @as(u32, @intCast(expected_arr[i].integer))) {
                    ok = false;
                    break;
                }
            }
        }
        const dec = try tok.decode(got, true);
        defer gpa.free(dec);
        const dec_ok = std.mem.eql(u8, dec, text);
        std.debug.print("  [{s}] {s:12} len={d}/{d} dec_ok={}\n", .{ if (ok and dec_ok) "PASS" else "FAIL", name, got.len, expected_arr.len, dec_ok });
        if (!ok or !dec_ok) all_ok = false;
    }
    return if (all_ok) 0 else 1;
}

fn findFatbin(gpa: Allocator, explicit: ?[]const u8) ![]u8 {
    if (explicit) |p| return try config.readFileAlloc(gpa, p);
    const candidates = [_][]const u8{
        "zig-out/fatbin/m5_kernels.fatbin",
        "/tmp/m5_kernels.fatbin",
        "/home/robin/nemochonk-lab/TensorFold-ml5/zig-out/fatbin/m5_kernels.fatbin",
    };
    for (candidates) |p| {
        if (config.readFileAlloc(gpa, p)) |bytes| return bytes else |_| {}
    }
    return error.FatbinNotFound;
}

fn cmdParity(gpa: Allocator, model_dir: []const u8, fixtures_dir: []const u8, fatbin_path: ?[]const u8, qmode: weights_mod.QuantMode, mtp_depth: usize, use_graphs: bool, expert_map_path: ?[]const u8, draft_vocab: usize) !u8 {
    const t_total = nowNs();
    var cfg = try config.ModelConfig.loadFromDir(gpa, model_dir);
    defer cfg.deinit(gpa);
    var tok = try tekken_mod.Tekken.load(gpa, model_dir);
    defer tok.deinit();

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();

    const fatbin = try findFatbin(gpa, fatbin_path);
    defer gpa.free(fatbin);
    var kernels = try kernels_mod.Kernels.init(&driver, fatbin);
    defer kernels.deinit();

    var index = try st.SafetensorsIndex.open(gpa, model_dir);
    defer index.deinit();

    var em_opt: ?emap.ExpertKeepMap = if (expert_map_path) |p| try emap.ExpertKeepMap.load(gpa, p) else null;
    defer if (em_opt) |*em| em.deinit();
    const dsl = if (mtp_depth > 0 and draft_vocab > 0 and draft_vocab < cfg.vocab_size) try tok.buildDraftShortlist(gpa, draft_vocab) else null;
    defer if (dsl) |sl| gpa.free(sl);
    var weights = try weights_mod.ModelWeights.load(gpa, &driver, ctx.handle, &kernels, &cfg, &index, qmode, true, mtp_depth > 0, 12, if (em_opt) |*em| em else null, dsl);
    defer weights.deinit();
    std.debug.print("Loaded {d:.2} GiB to GPU in {d:.2} s (quant={s}, mtp={d})\n", .{
        @as(f64, @floatFromInt(weights.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        weights.load_ms / 1000.0,
        @tagName(qmode),
        mtp_depth,
    });

    var eng = try engine_mod.Engine.init(gpa, &driver, &cfg, &kernels, &weights, 4096, 64, use_graphs);
    defer eng.deinit();

    const ref_json_path = try std.fs.path.join(gpa, &.{ fixtures_dir, "nano_ref.json" });
    defer gpa.free(ref_json_path);
    const ref_raw = try config.readFileAlloc(gpa, ref_json_path);
    defer gpa.free(ref_raw);
    const ref_parsed = try std.json.parseFromSlice(std.json.Value, gpa, ref_raw, .{});
    defer ref_parsed.deinit();

    const prompt_arr = ref_parsed.value.object.get("prompt_ids").?.array.items;
    var prompt_ids = try gpa.alloc(u32, prompt_arr.len);
    defer gpa.free(prompt_ids);
    for (prompt_arr, 0..) |v, i| prompt_ids[i] = @intCast(v.integer);
    const expected_arr = ref_parsed.value.object.get("greedy_16_ids").?.array.items;

    var capture: engine_mod.ParityCapture = .{ .capture_embed = true };
    defer capture.deinit(gpa);

    const first_tok = try eng.forwardStep(prompt_ids, &capture);
    const checks = [_]struct { name: []const u8, file: []const u8, got: ?[]f32 }{
        .{ .name = "after_embed", .file = "after_embed.f32", .got = capture.after_embed },
        .{ .name = "after_layer0", .file = "after_layer0.f32", .got = capture.after_layer0 },
        .{ .name = "after_layer1", .file = "after_layer1.f32", .got = capture.after_layer1 },
        .{ .name = "after_layer2", .file = "after_layer2.f32", .got = capture.after_layer2 },
        .{ .name = "moe0_router_logits", .file = "moe0_router_logits.f32", .got = capture.moe0_router_logits },
        .{ .name = "after_layer3", .file = "after_layer3.f32", .got = capture.after_layer3 },
    };
    for (checks) |ck| {
        if (ck.got) |g| {
            const p = try std.fs.path.join(gpa, &.{ fixtures_dir, ck.file });
            defer gpa.free(p);
            const r = try loadF32File(gpa, p);
            defer gpa.free(r);
            compareTensors(ck.name, g, r);
        }
    }

    var gen: [16]u32 = undefined;
    var stats: engine_mod.MtpStats = .{};
    const t_dec = nowNs();
    if (mtp_depth > 0) {
        _ = try eng.decodeMtpK(mtp_depth, prompt_ids, first_tok, tok.eos_id, &gen, &stats);
    } else {
        gen[0] = first_tok;
        for (1..16) |step| {
            const cur = [_]u32{gen[step - 1]};
            gen[step] = try eng.forwardStep(&cur, null);
        }
    }
    const dec_ms = @as(f64, @floatFromInt(nowNs() - t_dec)) / 1e6;

    var matches: usize = 0;
    for (0..16) |i| {
        if (gen[i] == @as(u32, @intCast(expected_arr[i].integer))) matches += 1;
    }
    const gen_text = try tok.decode(&gen, true);
    defer gpa.free(gen_text);

    std.debug.print("\n=== GREEDY 16-TOKEN PARITY (quant={s}, mtp={d}) ===\n", .{ @tagName(qmode), mtp_depth });
    std.debug.print("Matches: {d}/16\n", .{matches});
    std.debug.print("Got Txt: \"{s}\"\n", .{gen_text});
    if (mtp_depth > 0 and stats.verify_cycles > 0) {
        const avg_acc = @as(f64, @floatFromInt(stats.total_accepted)) / @as(f64, @floatFromInt(stats.verify_cycles));
        std.debug.print("MTP-3:   {d} cycles, {d} accepted (avg {d:.2} tok/cycle)\n", .{ stats.verify_cycles, stats.total_accepted, avg_acc });
    }
    std.debug.print("Decode:  15 tokens in {d:.1} ms = {d:.2} tok/s | total={d:.2} s\n", .{
        dec_ms, 15.0 / (dec_ms / 1000.0), @as(f64, @floatFromInt(nowNs() - t_total)) / 1e9,
    });
    return if (matches == 16) 0 else 1;
}

fn cmdBench(gpa: Allocator, model_dir: []const u8, prompt_text: []const u8, max_tokens: usize, reps: usize, fatbin_path: ?[]const u8, qmode: weights_mod.QuantMode, mtp_depth: usize, verify_mtp: bool, use_graphs: bool, chat_mode: bool, ssd_experts: bool, ssd_cache_gib: ?f64, expert_map_path: ?[]const u8, draft_vocab: usize) !u8 {
    var cfg = try config.ModelConfig.loadFromDir(gpa, model_dir);
    defer cfg.deinit(gpa);
    var tok = try tekken_mod.Tekken.load(gpa, model_dir);
    defer tok.deinit();

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();

    const fatbin = try findFatbin(gpa, fatbin_path);
    defer gpa.free(fatbin);
    var kernels = try kernels_mod.Kernels.init(&driver, fatbin);
    defer kernels.deinit();

    var index = try st.SafetensorsIndex.open(gpa, model_dir);
    defer index.deinit();

    const eff_graphs = use_graphs and !ssd_experts;
    var em_opt: ?emap.ExpertKeepMap = if (expert_map_path) |p| try emap.ExpertKeepMap.load(gpa, p) else null;
    defer if (em_opt) |*em| em.deinit();
    const dsl = if ((mtp_depth > 0 or verify_mtp) and draft_vocab > 0 and draft_vocab < cfg.vocab_size) try tok.buildDraftShortlist(gpa, draft_vocab) else null;
    defer if (dsl) |sl| gpa.free(sl);
    var weights = try weights_mod.ModelWeights.load(gpa, &driver, ctx.handle, &kernels, &cfg, &index, qmode, !ssd_experts, mtp_depth > 0 or verify_mtp, 12, if (em_opt) |*em| em else null, dsl);
    defer weights.deinit();
    std.debug.print("Loaded {d:.2} GiB in {d:.2} s (quant={s}, mtp={d}, graphs={}, ssd_experts={})\n", .{
        @as(f64, @floatFromInt(weights.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        weights.load_ms / 1000.0,
        @tagName(qmode),
        mtp_depth,
        eff_graphs,
        ssd_experts,
    });

    var ssd_cache: ?*residency_mod.SSDExpertCache = null;
    if (ssd_experts) {
        ssd_cache = try residency_mod.SSDExpertCache.init(gpa, &driver, &cfg, &index, ssd_cache_gib);
    }
    defer if (ssd_cache) |sc| sc.deinit();

    const max_seq_b: usize = if (ssd_experts) 4096 else 8192;
    const max_batch_b: usize = if (ssd_experts) 16 else 1024;
    var eng = try engine_mod.Engine.init(gpa, &driver, &cfg, &kernels, &weights, max_seq_b, max_batch_b, eff_graphs);
    defer eng.deinit();
    eng.ssd_cache = ssd_cache;

    const prompt_ids = if (chat_mode) try tok.encodeChat(null, prompt_text) else try tok.encode(prompt_text, true);
    defer gpa.free(prompt_ids);

    // Optional strict 100% bit-exact MTP=0 vs MTP=3 parity verification across ALL max_tokens!
    var ref_gen: ?[]u32 = null;
    defer if (ref_gen) |rg| gpa.free(rg);
    if (verify_mtp) {
        try eng.reset();
        var rg = try gpa.alloc(u32, max_tokens);
        var next = try eng.forwardStep(prompt_ids, null);
        rg[0] = next;
        var rc: usize = 1;
        while (rc < max_tokens and next != tok.eos_id) : (rc += 1) {
            const cur = [_]u32{next};
            next = try eng.forwardStep(&cur, null);
            rg[rc] = next;
        }
        ref_gen = rg[0..rc];
        std.debug.print("[VERIFY-MTP] Captured exact MTP=0 reference ({d} tokens)\n", .{rc});
    }

    for (0..reps) |r| {
        try eng.reset();
        const t0 = nowNs();
        const first = if (ssd_experts) try eng.prefillPrompt(prompt_ids, mtp_depth > 0) else try eng.forwardStep(prompt_ids, null);
        const t1 = nowNs();

        var gen = try gpa.alloc(u32, max_tokens);
        defer gpa.free(gen);
        var stats: engine_mod.MtpStats = .{};
        var count: usize = 0;

        if (mtp_depth > 0) {
            count = try eng.decodeMtpK(mtp_depth, prompt_ids, first, tok.eos_id, gen, &stats);
        } else {
            gen[0] = first;
            var next = first;
            count = 1;
            while (count < max_tokens and next != tok.eos_id) : (count += 1) {
                const cur = [_]u32{next};
                next = try eng.forwardStep(&cur, null);
                gen[count] = next;
            }
        }
        const t2 = nowNs();
        const pf_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        const dec_s = @as(f64, @floatFromInt(t2 - t1)) / 1e9;
        const dec_toks = @as(f64, @floatFromInt(count - 1));
        if (mtp_depth > 0 and stats.verify_cycles > 0) {
            const avg_acc = @as(f64, @floatFromInt(stats.total_accepted)) / @as(f64, @floatFromInt(stats.verify_cycles));
            std.debug.print("Rep {d}: prefill={d} toks in {d:.1} ms | decode={d} toks in {d:.2} s = {d:.2} tok/s (MTP-3 avg_accept={d:.2} tok/cycle)\n", .{
                r + 1, prompt_ids.len, pf_ms, count - 1, dec_s, if (dec_s > 0) dec_toks / dec_s else 0, avg_acc,
            });
        } else {
            std.debug.print("Rep {d}: prefill={d} toks in {d:.1} ms | decode={d} toks in {d:.2} s = {d:.2} tok/s\n", .{
                r + 1, prompt_ids.len, pf_ms, count - 1, dec_s, if (dec_s > 0) dec_toks / dec_s else 0,
            });
        }
        if (ssd_cache) |sc| {
            const st_s = sc.stats;
            const read_gib = @as(f64, @floatFromInt(st_s.bytes_read)) / (1024.0 * 1024.0 * 1024.0);
            const stall_ms = @as(f64, @floatFromInt(st_s.stall_ns)) / 1e6;
            std.debug.print("  [SSD-Cache] hit_rate={d:.1}% ({d}/{d}) | misses={d} ({d:.2} GiB read) | exposed_stall={d:.1} ms\n", .{
                st_s.hitRatePct(), st_s.hits, st_s.lookups, st_s.misses, read_gib, stall_ms,
            });
            sc.resetStats();
        }

        if (r == 0) {
            if (ref_gen) |rg| {
                var same: usize = 0;
                const cmp_len = @min(rg.len, count);
                var first_diff: ?usize = null;
                for (0..cmp_len) |i| {
                    if (rg[i] == gen[i]) { same += 1; }
                    else if (first_diff == null) { first_diff = i; }
                }
                std.debug.print("[VERIFY-MTP] MTP=3 vs MTP=0 EXACT TOKEN MATCH: {d}/{d} (len {d} vs {d}) first_diff={?}\n", .{ same, cmp_len, count, rg.len, first_diff });
                std.debug.print("  ref[0..16]: {any}\n", .{rg[0..@min(16, rg.len)]});
                std.debug.print("  mtp[0..16]: {any}\n", .{gen[0..@min(16, count)]});
                if (same != cmp_len or count != rg.len) return 1;
            }
            const out_txt = try tok.decode(gen[0..count], true);
            defer gpa.free(out_txt);
            std.debug.print("Output: {s}\n", .{out_txt});
        }
    }
    return 0;
}

fn cmdServe(
    gpa: Allocator,
    model_dir: []const u8,
    port: u16,
    max_seq: usize,
    fatbin_override: ?[]const u8,
    quant: weights_mod.QuantMode,
    mtp_depth: usize,
    use_graphs: bool,
    ssd_experts: bool,
    ssd_cache_gib: ?f64,
    expert_map_path: ?[]const u8,
    draft_vocab: usize,
) !u8 {
    var cfg = try config.ModelConfig.loadFromDir(gpa, model_dir);
    defer cfg.deinit(gpa);
    var tok = try tekken_mod.Tekken.load(gpa, model_dir);
    defer tok.deinit();

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();

    const fatbin = try findFatbin(gpa, fatbin_override);
    defer gpa.free(fatbin);
    var kernels = try kernels_mod.Kernels.init(&driver, fatbin);
    defer kernels.deinit();

    var index = try st.SafetensorsIndex.open(gpa, model_dir);
    defer index.deinit();

    const eff_graphs = use_graphs and !ssd_experts;
    var em_opt: ?emap.ExpertKeepMap = if (expert_map_path) |p| try emap.ExpertKeepMap.load(gpa, p) else null;
    defer if (em_opt) |*em| em.deinit();
    const dsl = if (mtp_depth > 0 and draft_vocab > 0 and draft_vocab < cfg.vocab_size) try tok.buildDraftShortlist(gpa, draft_vocab) else null;
    defer if (dsl) |sl| gpa.free(sl);
    var w = try weights_mod.ModelWeights.load(gpa, &driver, ctx.handle, &kernels, &cfg, &index, quant, !ssd_experts, mtp_depth > 0, 12, if (em_opt) |*em| em else null, dsl);
    defer w.deinit();
    std.debug.print("Loaded {d:.2} GiB in {d:.2} s (quant={s}, mtp={d}, graphs={}, max_seq={d}, ssd_experts={})\n", .{
        @as(f64, @floatFromInt(w.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        w.load_ms / 1000.0,
        @tagName(quant),
        mtp_depth,
        eff_graphs,
        max_seq,
        ssd_experts,
    });

    var ssd_cache: ?*residency_mod.SSDExpertCache = null;
    if (ssd_experts) {
        ssd_cache = try residency_mod.SSDExpertCache.init(gpa, &driver, &cfg, &index, ssd_cache_gib);
    }
    defer if (ssd_cache) |sc| sc.deinit();

    const max_batch_s: usize = if (ssd_experts) 16 else 1024;
    var eng = try engine_mod.Engine.initWithSlots(gpa, &driver, &cfg, &kernels, &w, max_seq, max_batch_s, eff_graphs, 8);
    defer eng.deinit();
    eng.ssd_cache = ssd_cache;

    try server_mod.runServer(gpa, &driver, ctx.handle, model_dir, port, &tok, &eng, mtp_depth);
    return 0;
}


fn cmdProfileRoutes(
    gpa: Allocator,
    model_dir: []const u8,
    corpus_path: []const u8,
    out_path: []const u8,
    fatbin_path: ?[]const u8,
    qmode: weights_mod.QuantMode,
    use_mtp: bool,
    ssd_experts: bool,
    ssd_cache_gib: ?f64,
) !u8 {
    var cfg = try config.ModelConfig.loadFromDir(gpa, model_dir);
    defer cfg.deinit(gpa);
    var tok = try tekken_mod.Tekken.load(gpa, model_dir);
    defer tok.deinit();
    var index = try st.SafetensorsIndex.open(gpa, model_dir);
    defer index.deinit();

    var driver = try cuda.Driver.open();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();

    const fatbin = try findFatbin(gpa, fatbin_path);
    defer gpa.free(fatbin);
    var kernels = try kernels_mod.Kernels.init(&driver, fatbin);
    defer kernels.deinit();

    var weights = try weights_mod.ModelWeights.load(gpa, &driver, ctx.handle, &kernels, &cfg, &index, qmode, !ssd_experts, use_mtp, 12, null, null);
    defer weights.deinit();

var ssd_cache: ?*residency_mod.SSDExpertCache = null;
    if (ssd_experts) {
        ssd_cache = try residency_mod.SSDExpertCache.init(gpa, &driver, &cfg, &index, ssd_cache_gib);
    }
    defer if (ssd_cache) |sc| sc.deinit();

    var eng = try engine_mod.Engine.init(gpa, &driver, &cfg, &kernels, &weights, 2048, 64, false);
    eng.ssd_cache = ssd_cache;
    defer eng.deinit();

    // Allocate per-layer saliency & count arrays (+1 for MTP layer)
    var moe_subs: std.ArrayListUnmanaged(i32) = .empty;
    defer moe_subs.deinit(gpa);
    for (cfg.blocks) |blk| {
        if (blk.ffn == .moe) try moe_subs.append(gpa, @intCast(blk.ffn_sub_idx));
    }
    try moe_subs.append(gpa, -1); // MTP slot at end

    const n_layers = moe_subs.items.len;
    const sal = try gpa.alloc([512]f64, n_layers);
    defer gpa.free(sal);
    const cnt = try gpa.alloc([512]u64, n_layers);
    defer gpa.free(cnt);
    for (0..n_layers) |l| {
        sal[l] = @splat(0.0);
        cnt[l] = @splat(0);
    }
    eng.route_saliency = sal;
    eng.route_counts = cnt;

    const corpus_raw = try config.readFileAlloc(gpa, corpus_path);
    defer gpa.free(corpus_raw);

    var line_it = std.mem.splitScalar(u8, corpus_raw, '\n');
    var n_prompts: usize = 0;
    var total_toks: usize = 0;
    while (line_it.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r\n");
        if (line.len == 0) continue;
        n_prompts += 1;
        const pids = try tok.encodeChat(null, line);
        defer gpa.free(pids);
        try eng.reset();
        var next_tok = try eng.prefillPrompt(pids, use_mtp and weights.mtp.loaded);
        total_toks += pids.len;
        var gen_toks: usize = 0;
        if (use_mtp and weights.mtp.loaded) {
            var gen_buf: [64]u32 = undefined;
            var mst: engine_mod.MtpStats = .{};
            gen_toks = try eng.decodeMtp3(pids, next_tok, tok.eos_id, gen_buf[0..12], &mst);
            total_toks += gen_toks;
        } else {
            while (gen_toks < 12 and next_tok != 2) : (gen_toks += 1) {
                next_tok = try eng.forwardStep(&.{next_tok}, null);
                total_toks += 1;
            }
        }
        std.debug.print("[profile-routes] prompt {d}: in={d} gen={d} (total_toks={d})\n", .{ n_prompts, pids.len, gen_toks, total_toks });
    }

    // Write JSON stats file cleanly via C file descriptor
    var out_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer out_buf.deinit(gpa);
    try out_buf.appendSlice(gpa, "{\n  \"total_tokens\": ");
    var num_b: [64]u8 = undefined;
    try out_buf.appendSlice(gpa, try std.fmt.bufPrint(&num_b, "{d},\n  \"layers\": [\n", .{total_toks}));
    for (0..n_layers) |l| {
        try out_buf.appendSlice(gpa, try std.fmt.bufPrint(&num_b, "    {{\"sublayer\": {d}, \"saliency\": [", .{moe_subs.items[l]}));
        for (0..512) |e| {
            if (e > 0) try out_buf.append(gpa, ',');
            try out_buf.appendSlice(gpa, try std.fmt.bufPrint(&num_b, "{d:.4}", .{sal[l][e]}));
        }
        try out_buf.appendSlice(gpa, "], \"counts\": [");
        for (0..512) |e| {
            if (e > 0) try out_buf.append(gpa, ',');
            try out_buf.appendSlice(gpa, try std.fmt.bufPrint(&num_b, "{d}", .{cnt[l][e]}));
        }
        try out_buf.appendSlice(gpa, if (l + 1 < n_layers) "]},\n" else "]}\n");
    }
    try out_buf.appendSlice(gpa, "  ]\n}\n");

    const c_out = try gpa.dupeSentinel(u8, out_path, 0);
    defer gpa.free(c_out);
    const fd = std.c.open(c_out.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, @as(c_uint, 0o644)));
    if (fd < 0) return error.WriteFailed;
    defer _ = std.c.close(fd);
    var written: usize = 0;
    while (written < out_buf.items.len) {
        const w = std.c.write(fd, out_buf.items.ptr + written, out_buf.items.len - written);
        if (w <= 0) return error.WriteFailed;
        written += @intCast(w);
    }
    std.debug.print("[profile-routes] Saved {d} layers ({d} tokens) -> {s}\n", .{ n_layers, total_toks, out_path });
    return 0;
}

pub fn main(init: std.process.Init) !u8 {
    const arena = init.arena.allocator();
    const gpa = std.heap.c_allocator;
    const argv = try init.minimal.args.toSlice(arena);
    if (argv.len < 2) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    const cmd = argv[1];
    var model_dir: []const u8 = "";
    var fixtures: []const u8 = "";
    var fixtures_dir: []const u8 = "";
    var fatbin_path: ?[]const u8 = null;
    var prompt: []const u8 = "The capital of France is";
    var max_tokens: usize = 128;
    var reps: usize = 3;
    var qmode: weights_mod.QuantMode = .lossless;
    var mtp_depth: usize = 3;
    var use_graphs: bool = true;
    var verify_mtp: bool = false;
    var chat_mode: bool = false;
    var port: u16 = 8000;
    var max_seq: usize = 8192;
    var ssd_experts: bool = false;
    var ssd_cache_gib: ?f64 = null;
    var expert_map_path: ?[]const u8 = null;
    var draft_vocab: usize = 98304;
    var corpus_path: []const u8 = "";
    var out_path: []const u8 = "";

    var i: usize = 2;
    while (i < argv.len) : (i += 1) {
        const k = argv[i];
        if (std.mem.eql(u8, k, "--no-graphs")) {
            use_graphs = false;
            continue;
        }
        if (std.mem.eql(u8, k, "--verify-mtp")) {
            verify_mtp = true;
            continue;
        }
        if (std.mem.eql(u8, k, "--chat")) {
            chat_mode = true;
            continue;
        }
        if (std.mem.eql(u8, k, "--ssd-experts")) {
            ssd_experts = true;
            continue;
        }
        if (i + 1 >= argv.len) break;
        const v = argv[i + 1];
        i += 1;
        if (std.mem.eql(u8, k, "--model")) model_dir = v
        else if (std.mem.eql(u8, k, "--fixtures")) fixtures = v
        else if (std.mem.eql(u8, k, "--fixtures-dir")) fixtures_dir = v
        else if (std.mem.eql(u8, k, "--fatbin")) fatbin_path = v
        else if (std.mem.eql(u8, k, "--prompt")) prompt = v
        else if (std.mem.eql(u8, k, "--max-tokens")) max_tokens = try std.fmt.parseInt(usize, v, 10)
        else if (std.mem.eql(u8, k, "--reps")) reps = try std.fmt.parseInt(usize, v, 10)
        else if (std.mem.eql(u8, k, "--mtp")) mtp_depth = try std.fmt.parseInt(usize, v, 10)
        else if (std.mem.eql(u8, k, "--port")) port = try std.fmt.parseInt(u16, v, 10)
        else if (std.mem.eql(u8, k, "--max-seq")) max_seq = try std.fmt.parseInt(usize, v, 10)
        else if (std.mem.eql(u8, k, "--ssd-cache-gib")) ssd_cache_gib = try std.fmt.parseFloat(f64, v)
        else if (std.mem.eql(u8, k, "--expert-map")) expert_map_path = v
        else if (std.mem.eql(u8, k, "--draft-vocab")) draft_vocab = try std.fmt.parseInt(usize, v, 10)
        else if (std.mem.eql(u8, k, "--corpus")) corpus_path = v
        else if (std.mem.eql(u8, k, "--out")) out_path = v
        else if (std.mem.eql(u8, k, "--quant")) {
            if (std.mem.eql(u8, v, "bf16")) qmode = .bf16
            else if (std.mem.eql(u8, v, "lossless")) qmode = .lossless
            else if (std.mem.eql(u8, v, "mxfp8-full")) qmode = .mxfp8_full
            else if (std.mem.eql(u8, v, "h2")) qmode = .h2
            else if (std.mem.eql(u8, v, "h3")) qmode = .h3
            else return error.InvalidQuantMode;
        }
    }

    if (std.mem.eql(u8, cmd, "tekken-test")) {
        return cmdTekkenTest(gpa, model_dir, fixtures);
    } else if (std.mem.eql(u8, cmd, "parity")) {
        return cmdParity(gpa, model_dir, fixtures_dir, fatbin_path, qmode, mtp_depth, use_graphs, expert_map_path, draft_vocab);
    } else if (std.mem.eql(u8, cmd, "generate")) {
        return cmdBench(gpa, model_dir, prompt, max_tokens, 1, fatbin_path, qmode, mtp_depth, verify_mtp, use_graphs, chat_mode, ssd_experts, ssd_cache_gib, expert_map_path, draft_vocab);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        return cmdServe(gpa, model_dir, port, max_seq, fatbin_path, qmode, mtp_depth, use_graphs, ssd_experts, ssd_cache_gib, expert_map_path, draft_vocab);
    } else if (std.mem.eql(u8, cmd, "profile-routes")) {
        return cmdProfileRoutes(gpa, model_dir, corpus_path, out_path, fatbin_path, qmode, mtp_depth > 0, ssd_experts, ssd_cache_gib);
    } else if (std.mem.eql(u8, cmd, "bench")) {
        return cmdBench(gpa, model_dir, prompt, max_tokens, reps, fatbin_path, qmode, mtp_depth, verify_mtp, use_graphs, chat_mode, ssd_experts, ssd_cache_gib, expert_map_path, draft_vocab);
    }
    std.debug.print("Unknown subcommand: {s}\n{s}", .{ cmd, usage });
    return 2;
}
