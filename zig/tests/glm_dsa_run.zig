//! GLM-5.3 on the pair without the server: rank 0 runs a prompt and its greedy reply, rank 1 follows.
const std = @import("std");
const platform = @import("sys");
const tf = @import("tensorfold");
const tok = @import("tokenizer");
const g = tf.glm_dsa;
const a = std.heap.page_allocator;

const usage =
    \\tf-glm-dsa-run MODEL_DIR SETTINGS_JSON PROMPT (a .txt file: a user message in GLM's chat format; else token ids)
    \\GLM_LAYERS (the first N layers), GLM_MAX (reply tokens, 64), GLM_CONTEXT (8192), GLM_DEPTH (MTP drafts a round, 0),
    \\GLM_LIMIT_GB (this Mac's load limit, 70% of RAM), GLM_REPEAT (runs of the prompt, 1), GLM_FORCED=1 (the prompt's
    \\next-token agreement, each row's pick against the token after it), GLM_CHUNK (prompt rows a window, 256)
;

fn env(name: [:0]const u8, default: u64) u64 {
    const v = platform.c.getenv(name) orelse return default;
    return std.fmt.parseInt(u64, std.mem.span(v), 10) catch default;
}

fn seconds(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const argv = try init.minimal.args.toSlice(init.arena.allocator());
    if (argv.len < 4) {
        std.debug.print("{s}\n", .{usage});
        return error.Usage;
    }
    var ram: u64 = 0;
    var len: usize = 8;
    if (platform.c.sysctlbyname("hw.memsize", &ram, &len, null, 0) != 0) return error.NoRamSize;
    const limit = env("GLM_LIMIT_GB", ram * 7 / 10 / 1_000_000_000) * 1_000_000_000;
    const layers: ?u32 = if (platform.c.getenv("GLM_LAYERS") != null) @intCast(env("GLM_LAYERS", 78)) else null;
    const default_depth: u64 = if (platform.c.getenv("GLM_DRAFTER") != null) 7 else 0;
    const depth: u32 = @intCast(env("GLM_DEPTH", default_depth));
    const settings: ?[]const u8 = if (std.mem.eql(u8, argv[2], "none") or std.mem.eql(u8, argv[2], "-")) null else argv[2];
    const e = try g.engine.Engine.load(a, io, argv[1], settings, layers, depth > 0 and platform.c.getenv("GLM_DRAFTER") == null, @intCast(env("GLM_CONTEXT", 8192)), 1, limit);
    defer e.deinit();
    std.debug.print("rank {d}: loaded in {d:.1} s, {d:.1} GB on the GPU ({d:.1} GB allocated)\n", .{ e.rank(), e.load_seconds, @as(f64, @floatFromInt(e.m.bytes)) / 1e9, @as(f64, @floatFromInt(e.device.allocated())) / 1e9 });
    if (e.rank() == 1) return g.follow.follow(e);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, argv[3], a, .limited(16 << 20));
    var t = try tok.loadTokenizer(io, a, try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{argv[1]}));
    var prompt: std.ArrayList(u32) = .empty;
    if (std.mem.endsWith(u8, argv[3], ".txt")) {
        const chat = try std.fmt.allocPrint(a, "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>{s}<|assistant|><think>", .{std.mem.trim(u8, text, " \n")});
        try prompt.appendSlice(a, try t.encode(a, chat));
    } else {
        var it = std.mem.tokenizeAny(u8, text, " \n\r\t,[]");
        while (it.next()) |w| try prompt.append(a, try std.fmt.parseInt(u32, w, 10));
    }
    const max = env("GLM_MAX", 64);
    if (platform.c.getenv("GLM_PROFILE") != null) {
        try profile(e, prompt.items);
        return;
    }
    if (platform.c.getenv("GLM_PROFILE_PROMPT") != null) {
        try profilePrompt(e, prompt.items);
        return;
    }
    if (platform.c.getenv("GLM_SWEEP_DEPTH") != null) {
        const depths = [_]u32{ 0, 4, 5, 6, 7 };
        for (depths) |d| {
            std.debug.print("\n========== DEPTH={d} ==========\n", .{d});
            try once(e, io, &t, prompt.items, max, d);
        }
        return;
    }
    for (0..env("GLM_REPEAT", 1)) |_| try once(e, io, &t, prompt.items, max, depth);
}

fn timeCb(e: *g.engine.Engine, cb: @TypeOf(e.queue.commandBuffer())) !f64 {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("profile GPU failure: {s}", .{msg});
        return error.GpuFailure;
    }
    return (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
}

fn profile(e: *g.engine.Engine, prompt: []const u32) !void {
    const mtl = @import("metal");
    const ly = g.layer;
    const kn = g.kernels;
    const m = &e.m;
    const c = &m.c;
    const hid = c.hidden;

    try g.follow.begin(e, 0, prompt);
    const n_pre: u32 = @intCast(@min(prompt.len, 16));
    _ = try g.follow.chunk(e, 0, 0, n_pre, false);

    const row_counts = [_]u32{ 1, 5, 8 };
    for (row_counts) |rows| {
        var toks: [16]u32 = undefined;
        for (0..16) |ri| toks[ri] = prompt[(ri * 3 + 1) % prompt.len];
        var out: [16]u32 = undefined;
        // Warmup full window
        try e.window(&.{.{ .slot = 0, .tokens = toks[0..rows] }}, &out);
        try e.keep(0, 1);

        var full_ms: f64 = 0;
        const reps: usize = 5;
        for (0..reps) |_| {
            try e.window(&.{.{ .slot = 0, .tokens = toks[0..rows] }}, &out);
            full_ms += e.gpu_ms;
            try e.keep(0, 1);
        }
        full_ms /= @floatFromInt(reps);

        // Per-stage breakdown over all loaded layers (averaged over 3 reps)
        var attn_full_ms: f64 = 0;
        var attn_full_n: usize = 0;
        var attn_shared_ms: f64 = 0;
        var attn_shared_n: usize = 0;
        var dense_mlp_ms: f64 = 0;
        var dense_mlp_n: usize = 0;
        var route_ms: f64 = 0;
        var shared_mlp_ms: f64 = 0;
        var exl3_gu_ms: f64 = 0;
        var exl3_down_ms: f64 = 0;
        var exl3_n: usize = 0;
        var pick_ms: f64 = 0;

        const s = e.s;
        var s0 = s;
        s0.rows = e.pass[0].rows;
        const last_pos = e.slots[0].len;
        const b_reps: usize = 3;
        for (0..b_reps) |_| {
            for (m.layers) |*L| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                // Attention
                {
                    const cb = e.queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    try ly.attention(&m.K, L, &s0, enc, c, rows, last_pos, null, .{ .buf = s0.x }, .{ .buf = s0.y });
                    enc.end();
                    const dt = try timeCb(e, cb);
                    if (L.w.full) {
                        attn_full_ms += dt;
                        attn_full_n += 1;
                    } else {
                        attn_shared_ms += dt;
                        attn_shared_n += 1;
                    }
                }
                switch (L.w.mlp) {
                    .dense => {
                        const cb = e.queue.commandBuffer();
                        const enc = cb.compute(.concurrent);
                        try ly.denseMlp(&m.K, L, &s0, enc, c, rows, .{ .buf = s0.x }, .{ .buf = s0.y });
                        enc.end();
                        dense_mlp_ms += try timeCb(e, cb);
                        dense_mlp_n += 1;
                    },
                    .exl3_moe => {
                        const exm = &(L.exl3.?);
                        const inter = c.moe_inter;
                        const pairs: u32 = rows * c.topk;
                        {
                            const cb = e.queue.commandBuffer();
                            const enc = cb.compute(.concurrent);
                            try ly.route(&m.K, L, &s0, enc, c, rows, .{ .buf = s0.x }, null, null);
                            enc.end();
                            route_ms += try timeCb(e, cb);
                        }
                        {
                            const cb = e.queue.commandBuffer();
                            const enc = cb.compute(.concurrent);
                            try ly.projectDense(&m.K, enc, .{ .buf = s0.x }, &L.k, L.groups[ly.Layer.mlp_gate_g], .{ .buf = s0.gu }, rows, hid, 2 * inter, true);
                            try ly.projectDense(&m.K, enc, .{ .buf = s0.x }, &L.k, L.groups[ly.Layer.mlp_up_g], .{ .buf = s0.gu, .off = inter * 4 }, rows, hid, 2 * inter, true);
                            enc.barrier();
                            kn.siluMul(&m.K.k, enc, .{ .buf = s0.gu }, .{ .width = inter, .x_stride = 2 * inter, .y_stride = inter }, .{ .buf = s0.act }, rows);
                            enc.barrier();
                            try ly.projectDense(&m.K, enc, .{ .buf = s0.act }, &L.k, L.groups[ly.Layer.mlp_down_g], .{ .buf = s0.exl3_shared }, rows, inter, hid, true);
                            enc.end();
                            shared_mlp_ms += try timeCb(e, cb);
                        }
                        {
                            const cb = e.queue.commandBuffer();
                            const enc = cb.compute(.concurrent);
                            exm.useResources(enc);
                            kn.exl3Group256(&m.K.k, enc, .{ .buf = s0.route[0] }, .{ .buf = s0.exl3_counts }, .{ .buf = s0.exl3_members }, .{ .buf = s0.exl3_meta }, .{
                                .pairs = pairs,
                                .cap = g.gpu.max_rows,
                                .experts = c.experts,
                                .gu_tiles = inter / 32,
                                .down_tiles = hid / 32,
                            });
                            kn.exl3RotateInGu(&m.K.k, enc, .{ .buf = s0.x }, .{ .buf = s0.route[0] }, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = s0.exl3_rot_g }, .{ .buf = s0.exl3_rot_u }, .{
                                .k = hid,
                                .pairs = pairs,
                                .topk = c.topk,
                            });
                            enc.barrier();
                            kn.exl3MatmulGu2M5(&m.K.k, enc, .{ .buf = s0.exl3_rot_g }, .{ .buf = s0.exl3_rot_u }, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = s0.exl3_counts }, .{ .buf = s0.exl3_members }, s0.exl3_meta, .{ .buf = s0.exl3_gate }, .{ .buf = s0.exl3_up }, .{
                                .k = hid,
                                .n = inter,
                                .cap = g.gpu.max_rows,
                                .experts = c.experts,
                            }, rows);
                            enc.barrier();
                            kn.exl3SwigluRot(&m.K.k, enc, .{ .buf = s0.exl3_gate }, .{ .buf = s0.exl3_up }, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = exm.descs[2] }, .{ .buf = s0.route[0] }, .{ .buf = s0.exl3_rot_d }, .{
                                .inter = inter,
                                .pairs = pairs,
                            });
                            enc.end();
                            exl3_gu_ms += try timeCb(e, cb);
                        }
                        {
                            const cb = e.queue.commandBuffer();
                            const enc = cb.compute(.concurrent);
                            exm.useResources(enc);
                            kn.exl3MatmulDownM5(&m.K.k, enc, .{ .buf = s0.exl3_rot_d }, .{ .buf = exm.descs[2] }, .{ .buf = s0.exl3_counts }, .{ .buf = s0.exl3_members }, s0.exl3_meta, .{ .buf = s0.exl3_down }, .{
                                .k = inter,
                                .n = hid,
                                .cap = g.gpu.max_rows,
                                .experts = c.experts,
                            }, rows);
                            enc.barrier();
                            kn.exl3DownCombine(&m.K.k, enc, .{ .buf = s0.exl3_down }, .{ .buf = exm.descs[2] }, .{ .buf = s0.route[0] }, .{ .buf = s0.route[1] }, .{ .buf = s0.exl3_shared }, .{ .buf = s0.y }, .{
                                .hidden = hid,
                                .rows = rows,
                                .topk = c.topk,
                            });
                            enc.end();
                            exl3_down_ms += try timeCb(e, cb);
                        }
                        exl3_n += 1;
                    },
                    .moe => {},
                }
            }
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = e.queue.commandBuffer();
                const enc = cb.compute(.serial);
                try m.pick(enc, .{ .buf = s0.x }, rows, .{ .buf = e.pass[0].picks });
                enc.end();
                pick_ms += try timeCb(e, cb);
            }
        }
        const af = if (attn_full_n > 0) attn_full_ms / @as(f64, @floatFromInt(attn_full_n)) else 0;
        const as = if (attn_shared_n > 0) attn_shared_ms / @as(f64, @floatFromInt(attn_shared_n)) else 0;
        const dm = if (dense_mlp_n > 0) dense_mlp_ms / @as(f64, @floatFromInt(dense_mlp_n)) else 0;
        const rt = if (exl3_n > 0) route_ms / @as(f64, @floatFromInt(exl3_n)) else 0;
        const sm = if (exl3_n > 0) shared_mlp_ms / @as(f64, @floatFromInt(exl3_n)) else 0;
        const egu = if (exl3_n > 0) exl3_gu_ms / @as(f64, @floatFromInt(exl3_n)) else 0;
        const ed = if (exl3_n > 0) exl3_down_ms / @as(f64, @floatFromInt(exl3_n)) else 0;
        const pk = pick_ms / @as(f64, @floatFromInt(b_reps));
        const est78 = 21.0 * af + 57.0 * as + 3.0 * dm + 75.0 * (rt + sm + egu + ed) + pk;
        std.debug.print(
            \\
            \\=== PROFILE rows={d} ({d} loaded layers) ===
            \\  full window ({d}L): {d:.2} ms
            \\  per-layer: attn_full={d:.3} ms  attn_shared={d:.3} ms  dense_mlp={d:.3} ms
            \\             route={d:.3} ms  shared_mlp={d:.3} ms  exl3_gu={d:.3} ms  exl3_down={d:.3} ms
            \\  lm_head+argmax: {d:.3} ms
            \\  --- 78L projected breakdown ---
            \\    21x attn_full   = {d:.1} ms
            \\    57x attn_shared = {d:.1} ms
            \\     3x dense_mlp   = {d:.1} ms
            \\    75x route       = {d:.1} ms
            \\    75x shared_mlp  = {d:.1} ms
            \\    75x exl3_gu     = {d:.1} ms
            \\    75x exl3_down   = {d:.1} ms
            \\     1x lm_head     = {d:.1} ms
            \\    TOTAL 78L est   = {d:.1} ms ({d:.2} tok/s @ 1 tok/round)
            \\
        , .{
            rows,         m.layers.len,
            m.layers.len, full_ms,
            af,           as,
            dm,           rt,
            sm,           egu,
            ed,           pk,
            21.0 * af,    57.0 * as,
            3.0 * dm,     75.0 * rt,
            75.0 * sm,    75.0 * egu,
            75.0 * ed,    pk,
            est78,        1000.0 / est78,
        });
        if (rows == 1 or rows == 8) {
            const L0 = &m.layers[0];
            const nh = c.localHeads();
            const a0 = L0.w.attn;
            const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s0.context, .proj_stride = g.weights.proj_width, .q_stride = nh * c.qHead(), .kvb_bf16 = @intFromBool(a0.kvb_bf16), .kv_fp8 = @intFromBool(L0.kv_fp8), .kvb = a0.kvb_w, .kvb_scale = a0.kvb_s };
            var mp = ma;
            mp.q_stride = c.q_lora;
            const ia: kn.IndexArgs = .{ .rows = rows, .slot_keys = s0.context, .proj_stride = g.weights.proj_width, .k_col = g.weights.wk_col, .w_col = g.weights.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s0.context, .kv_fp8 = @intFromBool(L0.kv_fp8), .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
            var sub: [7]f64 = @splat(0);
            for (0..5) |_| {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); try ly.projectDense(&m.K, enc, .{ .buf = s0.x }, &L0.k, L0.groups[ly.Layer.x_g], .{ .buf = s0.proj }, rows, hid, g.weights.proj_width, true); enc.end(); sub[0] += try timeCb(e, cb); }
                { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); kn.prep(&m.K.k, enc, .{ .buf = s0.proj }, L0.k.at(a0.q_norm), L0.k.at(a0.kv_norm), .{ .buf = m.K.inv }, .{ .buf = s0.rows, .off = s0.rows_off }, mp, .{ .buf = s0.q_resid }, .{ .buf = L0.cache }); if (L0.w.full) kn.indexKey(&m.K.k, enc, .{ .buf = s0.proj }, L0.k.at(a0.k_norm), L0.k.at(a0.k_bias), .{ .buf = m.K.inv }, .{ .buf = s0.rows, .off = s0.rows_off }, ia, .{ .buf = L0.index_cache.? }); enc.end(); sub[1] += try timeCb(e, cb); }
                { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); try ly.linear(&m.K, L0, enc, a0.q_b, L0.groups[ly.Layer.q_b_g], .{ .buf = s0.q_resid }, c.q_lora, .{ .buf = s0.rot }, .{ .buf = s0.q }, nh * c.qHead(), rows); if (L0.w.full) try ly.projectDense(&m.K, enc, .{ .buf = s0.q_resid }, &L0.k, L0.groups[ly.Layer.wq_b_g], .{ .buf = s0.qidx }, rows, c.q_lora, c.i_heads * c.i_dim, true); enc.end(); sub[2] += try timeCb(e, cb); }
                { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); if (L0.w.full) kn.indexTopk(&m.K.k, enc, .{ .buf = s0.qidx }, .{ .buf = s0.proj }, .{ .buf = L0.index_cache.? }, .{ .buf = s0.rows, .off = s0.rows_off }, ia, .{ .buf = s0.score }, .{ .buf = m.K.inv }, .{ .buf = s0.keys }, last_pos); kn.absorb(&m.K.k, enc, .{ .buf = s0.q }, L0.k.bytes, .{ .buf = s0.rows, .off = s0.rows_off }, ma, .{ .buf = s0.qlat }, .{ .buf = s0.qrope }, .{ .buf = m.K.inv }); enc.end(); sub[3] += try timeCb(e, cb); }
                { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); kn.attend(&m.K.k, enc, .{ .buf = s0.qlat }, .{ .buf = s0.qrope }, .{ .buf = s0.rows, .off = s0.rows_off }, .{ .buf = s0.keys }, .{ .buf = L0.cache }, ma, .{ .buf = s0.partial }, .{ .buf = s0.olat }); enc.end(); sub[4] += try timeCb(e, cb); }
                { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); try ly.projectDense(&m.K, enc, .{ .buf = s0.olat }, &L0.k, L0.groups[ly.Layer.uv_g], .{ .buf = s0.o }, rows, nh * c.kv_lora, nh * c.v_dim, true); enc.end(); sub[5] += try timeCb(e, cb); }
                { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); try ly.linear(&m.K, L0, enc, a0.o, L0.groups[ly.Layer.o_g], .{ .buf = s0.o }, nh * c.v_dim, .{ .buf = s0.rot }, .{ .buf = s0.y }, hid, rows); enc.end(); sub[6] += try timeCb(e, cb); }
            }
            for (&sub) |*v| v.* /= 5.0;
            std.debug.print("  attn L0 sub (ms, x78): x_g={d:.3}({d:.1}) prep={d:.3}({d:.1}) qb+wqb={d:.3}({d:.1}) abs+idx={d:.3}({d:.1}) att={d:.3}({d:.1}) uv_g={d:.3}({d:.1}) o_g={d:.3}({d:.1})\n", .{
                sub[0], sub[0] * 78.0, sub[1], sub[1] * 78.0, sub[2], sub[2] * 78.0, sub[3], sub[3] * 78.0, sub[4], sub[4] * 78.0, sub[5], sub[5] * 78.0, sub[6], sub[6] * 78.0,
            });
        }
    }
    g.follow.release(e, 0);
}

fn profilePrompt(e: *g.engine.Engine, prompt: []const u32) !void {
    const mtl = @import("metal");
    const ly = g.layer;
    const lp = g.layer_prompt;
    const kn = g.kernels;
    const m = &e.m;
    const c = &m.c;
    const hid = c.hidden;
    const nh = c.localHeads();
    const R = g.gpu.max_rows;

    const rows: u32 = g.gpu.prompt_rows;
    try g.follow.begin(e, 0, prompt);
    var at: u32 = 0;
    while (at + rows <= prompt.len) : (at += rows) {
        _ = try g.follow.chunk(e, 0, at, rows, false);
    }
    const pos0: u32 = at - rows;
    const q = &e.q;
    var s0 = e.s;
    s0.rows = e.pass[0].rows;
    const t = kn.Ref{ .buf = q.rows };

    // Time each stage on L0 (full+dense), L1 (shared+dense), L3 (full+exl3_moe), L4 (shared+exl3_moe)
    var st_full: [8]f64 = @splat(0);
    var st_shared: [8]f64 = @splat(0);
    var st_dense_mlp: f64 = 0;
    var st_route: f64 = 0;
    var st_shared_mlp: f64 = 0;
    var st_exl3_rot: f64 = 0;
    var st_exl3_gu: f64 = 0;
    var st_exl3_sw: f64 = 0;
    var st_exl3_down: f64 = 0;
    var st_exl3_comb: f64 = 0;

    const L0 = &m.layers[0];
    const L1 = &m.layers[1];
    const L3 = &m.layers[3];
    const reps: usize = 2;
    for (0..reps) |_| {
        inline for (.{ .{ L0, &st_full }, .{ L1, &st_shared } }) |pair| {
            const L = pair[0];
            const dst = pair[1];
            const a0 = L.w.attn;
            const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s0.context, .proj_stride = g.weights.proj_width, .q_stride = nh * c.qHead(), .kvb_bf16 = @intFromBool(a0.kvb_bf16), .kv_fp8 = @intFromBool(L.kv_fp8), .kvb = a0.kvb_w, .kvb_scale = a0.kvb_s };
            var mp = ma;
            mp.q_stride = c.q_lora;
            const ia: kn.IndexArgs = .{ .rows = rows, .slot_keys = s0.context, .proj_stride = g.weights.proj_width, .k_col = g.weights.wk_col, .w_col = g.weights.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s0.context, .kv_fp8 = @intFromBool(L.kv_fp8), .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.x }, L.k.dense(L.groups[ly.Layer.x_g]), .{ .buf = q.proj }, rows, hid, g.weights.proj_width, true); enc.end(); dst[0] += try timeCb(e, cb); }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); kn.prep(&m.K.k, enc, .{ .buf = q.proj }, L.k.at(a0.q_norm), L.k.at(a0.kv_norm), .{ .buf = m.K.inv }, t, mp, .{ .buf = q.q_resid }, .{ .buf = L.cache }); if (L.w.full) kn.indexKey(&m.K.k, enc, .{ .buf = q.proj }, L.k.at(a0.k_norm), L.k.at(a0.k_bias), .{ .buf = m.K.inv }, t, ia, .{ .buf = L.index_cache.? }); enc.end(); dst[1] += try timeCb(e, cb); }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.q_resid }, L.k.dense(L.groups[ly.Layer.q_b_g]), .{ .buf = q.qq }, rows, c.q_lora, nh * c.qHead(), true); if (L.w.full) kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.q_resid }, L.k.dense(L.groups[ly.Layer.wq_b_g]), .{ .buf = q.qidx }, rows, c.q_lora, c.i_heads * c.i_dim, true); enc.end(); dst[2] += try timeCb(e, cb); }
            if (L.w.full) {
                const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent);
                var ik: u32 = 0;
                while (ik < rows) : (ik += R) {
                    var iak = ia; iak.rows = @min(R, rows - ik);
                    const tk: kn.Ref = .{ .buf = q.rows, .off = @as(usize, ik) * @sizeOf(kn.Row) };
                    kn.indexTopk(&m.K.k, enc, .{ .buf = q.qidx, .off = @as(usize, ik) * c.i_heads * c.i_dim * 4 }, .{ .buf = q.proj, .off = @as(usize, ik) * g.weights.proj_width * 4 }, .{ .buf = L.index_cache.? }, tk, iak, .{ .buf = s0.score }, .{ .buf = m.K.inv }, .{ .buf = q.keys }, pos0 + ik + iak.rows - 1);
                    enc.barrier();
                }
                enc.end(); dst[3] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent);
                kn.absorbPromptBf16(&m.K.k, enc, .{ .buf = q.qq }, L.k.bytes, t, ma, .{ .buf = q.qlat }, .{ .buf = q.qrope }, .{ .buf = m.K.inv });
                enc.end(); dst[4] += try timeCb(e, cb);
            }
            {
                const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent);
                kn.attendPromptBf16(&m.K.k, enc, .{ .buf = q.qlat }, .{ .buf = q.qrope }, t, .{ .buf = q.keys }, .{ .buf = L.cache }, ma, .{ .buf = q.olat });
                enc.end(); dst[5] += try timeCb(e, cb);
            }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.olat }, L.k.dense(L.groups[ly.Layer.uv_g]), .{ .buf = q.o }, rows, nh * c.kv_lora, nh * c.v_dim, true); enc.end(); dst[6] += try timeCb(e, cb); }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.o }, L.k.dense(L.groups[ly.Layer.o_g]), .{ .buf = q.y }, rows, nh * c.v_dim, hid, true); enc.end(); dst[7] += try timeCb(e, cb); }
        }
        { const pool = mtl.objc.Pool.push(); defer pool.pop(); const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); try lp.denseMlp(&m.K, L0, q, enc, c, rows, .{ .buf = q.x }, .{ .buf = q.y }); enc.end(); st_dense_mlp += try timeCb(e, cb); }
        { const pool = mtl.objc.Pool.push(); defer pool.pop(); const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); try lp.route(&m.K, L3, &s0, q, enc, c, rows, .{ .buf = q.x }); enc.end(); st_route += try timeCb(e, cb); }
        {
            const pool = mtl.objc.Pool.push(); defer pool.pop();
            const inter = c.moe_inter;
            const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent);
            kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.x }, L3.k.dense(L3.groups[ly.Layer.mlp_gate_g]), .{ .buf = q.gu }, rows, hid, 2 * inter, true);
            kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.x }, L3.k.dense(L3.groups[ly.Layer.mlp_up_g]), .{ .buf = q.gu, .off = inter * 4 }, rows, hid, 2 * inter, true);
            enc.barrier();
            kn.siluMul(&m.K.k, enc, .{ .buf = q.gu }, .{ .width = inter, .x_stride = 2 * inter, .y_stride = inter }, .{ .buf = q.act }, rows);
            enc.barrier();
            kn.denseM5Prompt(&m.K.k, enc, .{ .buf = q.act }, L3.k.dense(L3.groups[ly.Layer.mlp_down_g]), .{ .buf = q.exl3_shared }, rows, inter, hid, true);
            enc.end(); st_shared_mlp += try timeCb(e, cb);
        }
        {
            const pool = mtl.objc.Pool.push(); defer pool.pop();
            const exm = &(L3.exl3.?);
            const inter = c.moe_inter;
            const pairs: u32 = rows * c.topk;
            const gate_ref: kn.Ref = .{ .buf = q.gu, .off = 0 };
            const up_ref: kn.Ref = .{ .buf = q.gu, .off = @as(usize, g.gpu.prompt_rows) * c.topk * inter * 4 };
            const down_ref: kn.Ref = .{ .buf = q.z, .off = 0 };
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); exm.useResources(enc); kn.exl3GroupPrompt(&m.K.k, enc, .{ .buf = q.pick }, .{ .buf = s0.exl3_counts }, .{ .buf = q.exl3_members }, .{ .buf = q.exl3_meta }, .{ .pairs = pairs, .cap = g.gpu.prompt_rows, .experts = c.experts, .gu_tiles = inter / 32, .down_tiles = hid / 32 }); kn.exl3RotateInGu(&m.K.k, enc, .{ .buf = q.x }, .{ .buf = q.pick }, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = q.exl3_rot_g }, .{ .buf = q.exl3_rot_u }, .{ .k = hid, .pairs = pairs, .topk = c.topk }); enc.end(); st_exl3_rot += try timeCb(e, cb); }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); exm.useResources(enc); kn.exl3MatmulGu2M5Prompt(&m.K.k, enc, .{ .buf = q.exl3_rot_g }, .{ .buf = q.exl3_rot_u }, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = s0.exl3_counts }, .{ .buf = q.exl3_members }, q.exl3_meta, gate_ref, up_ref, .{ .k = hid, .n = inter, .cap = g.gpu.prompt_rows, .experts = c.experts }); enc.end(); st_exl3_gu += try timeCb(e, cb); }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); exm.useResources(enc); kn.exl3SwigluRot(&m.K.k, enc, gate_ref, up_ref, .{ .buf = exm.descs[0] }, .{ .buf = exm.descs[1] }, .{ .buf = exm.descs[2] }, .{ .buf = q.pick }, .{ .buf = q.exl3_rot_d }, .{ .inter = inter, .pairs = pairs }); enc.end(); st_exl3_sw += try timeCb(e, cb); }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); exm.useResources(enc); kn.exl3MatmulDownM5Prompt(&m.K.k, enc, .{ .buf = q.exl3_rot_d }, .{ .buf = exm.descs[2] }, .{ .buf = s0.exl3_counts }, .{ .buf = q.exl3_members }, q.exl3_meta, down_ref, .{ .k = inter, .n = hid, .cap = g.gpu.prompt_rows, .experts = c.experts }); enc.end(); st_exl3_down += try timeCb(e, cb); }
            { const cb = e.queue.commandBuffer(); const enc = cb.compute(.concurrent); exm.useResources(enc); kn.exl3DownCombine(&m.K.k, enc, down_ref, .{ .buf = exm.descs[2] }, .{ .buf = q.pick }, .{ .buf = q.wts8 }, .{ .buf = q.exl3_shared }, .{ .buf = q.y }, .{ .hidden = hid, .rows = rows, .topk = c.topk }); enc.end(); st_exl3_comb += try timeCb(e, cb); }
        }
    }
    const r_f: f64 = @floatFromInt(reps);
    for (&st_full) |*v| v.* /= r_f;
    for (&st_shared) |*v| v.* /= r_f;
    st_dense_mlp /= r_f; st_route /= r_f; st_shared_mlp /= r_f;
    st_exl3_rot /= r_f; st_exl3_gu /= r_f; st_exl3_sw /= r_f; st_exl3_down /= r_f; st_exl3_comb /= r_f;

    var sum_f: f64 = 0; for (st_full) |v| sum_f += v;
    var sum_s: f64 = 0; for (st_shared) |v| sum_s += v;
    const exl3_tot = st_exl3_rot + st_exl3_gu + st_exl3_sw + st_exl3_down + st_exl3_comb;
    const tot78 = 21.0 * sum_f + 57.0 * sum_s + 3.0 * st_dense_mlp + 75.0 * (st_route + st_shared_mlp + exl3_tot);
    std.debug.print("\n=== PROMPT {d}-ROW PROFILE @ pos0={d} (ms/layer -> 78L proj) ===\n", .{ rows, pos0 });
    std.debug.print("  attn FULL  (x21): x_g={d:.2}({d:.0}) prep={d:.2}({d:.0}) qb+wqb={d:.2}({d:.0}) idxTopk={d:.2}({d:.0}) abs={d:.2}({d:.0}) att={d:.2}({d:.0}) uv={d:.2}({d:.0}) o={d:.2}({d:.0}) => {d:.0} ms\n", .{
        st_full[0], st_full[0]*21, st_full[1], st_full[1]*21, st_full[2], st_full[2]*21, st_full[3], st_full[3]*21, st_full[4], st_full[4]*21, st_full[5], st_full[5]*21, st_full[6], st_full[6]*21, st_full[7], st_full[7]*21, sum_f*21,
    });
    std.debug.print("  attn SHRD  (x57): x_g={d:.2}({d:.0}) prep={d:.2}({d:.0}) qb={d:.2}({d:.0})     abs={d:.2}({d:.0}) att={d:.2}({d:.0}) uv={d:.2}({d:.0}) o={d:.2}({d:.0}) => {d:.0} ms\n", .{
        st_shared[0], st_shared[0]*57, st_shared[1], st_shared[1]*57, st_shared[2], st_shared[2]*57, st_shared[4], st_shared[4]*57, st_shared[5], st_shared[5]*57, st_shared[6], st_shared[6]*57, st_shared[7], st_shared[7]*57, sum_s*57,
    });
    std.debug.print("  dense_mlp(x3)={d:.2}({d:.0})  route(x75)={d:.2}({d:.0})  shared_mlp(x75)={d:.2}({d:.0})\n", .{
        st_dense_mlp, st_dense_mlp*3, st_route, st_route*75, st_shared_mlp, st_shared_mlp*75,
    });
    std.debug.print("  exl3_moe  (x75): rot={d:.2}({d:.0}) gu2={d:.2}({d:.0}) swiglu={d:.2}({d:.0}) down={d:.2}({d:.0}) comb={d:.2}({d:.0}) => {d:.0} ms\n", .{
        st_exl3_rot, st_exl3_rot*75, st_exl3_gu, st_exl3_gu*75, st_exl3_sw, st_exl3_sw*75, st_exl3_down, st_exl3_down*75, st_exl3_comb, st_exl3_comb*75, exl3_tot*75,
    });
    std.debug.print("  TOTAL 78L ({d} rows): {d:.0} ms ({d:.1} tok/s prefill)\n", .{ rows, tot78, @as(f64, @floatFromInt(rows)) * 1000.0 / tot78 });
    g.follow.release(e, 0);
}

fn once(e: *g.engine.Engine, io: std.Io, t: *const tok.Tokenizer, prompt: []const u32, max: u64, depth: u32) !void {
    const forced = platform.c.getenv("GLM_FORCED") != null;
    var agree: usize = 0;
    const t0 = std.Io.Timestamp.now(io, .awake);
    try g.follow.begin(e, 0, prompt);
    var at: u32 = 0;
    var first: u32 = 0;
    while (at < prompt.len) {
        const n: u32 = @intCast(@min(env("GLM_CHUNK", g.gpu.prompt_rows), prompt.len - at));
        if (try g.follow.chunk(e, 0, at, n, forced)) |f| first = f;
        if (forced) for (e.picks(n), 0..) |p, r| {
            if (at + r + 1 < prompt.len and p == prompt[at + r + 1]) agree += 1;
        };
        at += n;
    }
    const t_prompt = seconds(io, t0);
    var reply: std.ArrayList(u32) = .empty;
    try reply.append(a, first);
    if (depth > 0) try g.follow.draft(e, &.{.{ .slot = 0, .prompt = true, .follow = &.{first}, .depth = depth }});
    var rounds: usize = 0;
    var gpu: f64 = 0;
    var drafted: usize = 0;
    var landed: usize = 0;
    var out: [16]u32 = undefined;
    const t1 = std.Io.Timestamp.now(io, .awake);
    while (reply.items.len < max and std.mem.indexOfScalar(u32, &e.m.c.eos, reply.items[reply.items.len - 1]) == null) {
        var toks: [16]u32 = undefined;
        toks[0] = reply.items[reply.items.len - 1];
        const h = e.held(0);
        @memcpy(toks[1..][0..h.len], h);
        const n = 1 + h.len;
        try g.follow.window(e, &.{.{ .slot = 0, .tokens = toks[0..n] }}, &out);
        gpu += e.gpu_ms;
        var kept: u32 = 1;
        while (kept < n and out[kept - 1] == toks[kept]) kept += 1;
        try g.follow.keep(e, 0, kept);
        try reply.appendSlice(a, out[0..kept]);
        rounds += 1;
        drafted += n - 1;
        landed += kept - 1;
        if (depth > 0) try g.follow.draft(e, &.{.{ .slot = 0, .prompt = false, .follow = out[0..kept], .depth = depth }});
    }
    const t_reply = seconds(io, t1);
    g.follow.release(e, 0);
    std.debug.print("reply ids:", .{});
    for (reply.items) |id| std.debug.print(" {d}", .{id});
    std.debug.print("\nreply: {s}\n", .{try t.decode(a, reply.items, false)});
    if (forced) std.debug.print("teacher-forced: {d} of {d} prompt rows pick the next prompt token\n", .{ agree, prompt.len - 1 });
    std.debug.print("\nprompt {d} tokens in {d:.2} s ({d:.1} tok/s); reply {d} tokens in {d} rounds, {d:.2} s ({d:.2} tok/s); drafts {d} landed of {d}\n", .{ prompt.len, t_prompt, @as(f64, @floatFromInt(prompt.len)) / t_prompt, reply.items.len, rounds, t_reply, @as(f64, @floatFromInt(reply.items.len - 1)) / t_reply, landed, drafted });
    std.debug.print("windows: {d:.2} ms of GPU time a round, {d:.2} ms a round in all\n", .{ gpu / @as(f64, @floatFromInt(@max(rounds, 1))), t_reply * 1000 / @as(f64, @floatFromInt(@max(rounds, 1))) });
}
