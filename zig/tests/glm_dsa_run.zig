//! GLM-5.3 on the pair without the server: rank 0 runs a prompt and its greedy reply, rank 1 follows.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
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
    const depth: u32 = @intCast(env("GLM_DEPTH", 0));
    const settings: ?[]const u8 = if (std.mem.eql(u8, argv[2], "solo") or std.mem.eql(u8, argv[2], "-")) null else argv[2];
    const e = try g.engine.Engine.load(a, io, argv[1], settings, layers, depth > 0, @intCast(env("GLM_CONTEXT", 8192)), 1, limit);
    defer e.deinit();
    std.debug.print("rank {d}: loaded in {d:.1} s, {d:.1} GB on the GPU ({d:.1} GB allocated)\n", .{ e.rank(), e.load_seconds, @as(f64, @floatFromInt(e.m.bytes)) / 1e9, @as(f64, @floatFromInt(e.device.allocated())) / 1e9 });
    if (e.rank() == 1) return g.follow.follow(e);
    if (std.mem.eql(u8, argv[3], "--profile")) return profile(e);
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
    for (0..env("GLM_REPEAT", 1)) |_| try once(e, io, &t, prompt.items, max, depth);
}

fn ngramLookup(prompt: []const u32, reply: []const u32, max_n: usize, out: []u32) usize {
    if (max_n == 0 or reply.len == 0) return 0;
    const total = prompt.len + reply.len;
    const at_fn = struct {
        inline fn get(p: []const u32, r: []const u32, idx: usize) u32 {
            return if (idx < p.len) p[idx] else r[idx - p.len];
        }
    }.get;
    for ([_]usize{ 5, 4, 3 }) |k| {
        if (total <= k) continue;
        var pos: usize = total - k;
        while (pos > 0) {
            pos -= 1;
            var ok = true;
            for (0..k) |j| {
                if (at_fn(prompt, reply, pos + j) != at_fn(prompt, reply, total - k + j)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                const avail = @min(max_n, total - (pos + k));
                if (avail == 0) continue;
                for (0..avail) |j| out[j] = at_fn(prompt, reply, pos + k + j);
                return avail;
            }
        }
    }
    return 0;
}

fn once(e: *g.engine.Engine, io: std.Io, t: *const tok.Tokenizer, prompt: []const u32, max: u64, depth: u32) !void {
    const forced = platform.c.getenv("GLM_FORCED") != null;
    const ngram_max: usize = @intCast(@min(env("GLM_NGRAM", 0), 15));
    const conf_mode = env("GLM_CONF", 0);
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
        const ng = ngramLookup(prompt, reply.items, ngram_max, toks[1..]);
        var n: usize = 1;
        if (ng > 0) {
            n = 1 + ng;
        } else {
            const h = e.held(0);
            const hc = e.heldConf(0);
            var take: usize = h.len;
            if (conf_mode == 1 and h.len > 0) {
                // Expected-tok/s optimal stopping for sparse MoE: maximize (1 + sum S_j) / cost(k).
                const costs = [_]f64{ 58.0, 79.0, 89.0, 105.0, 124.0, 143.0, 162.0, 181.0 };
                var best_k: usize = 0;
                var best_tps: f64 = 1.0 / costs[0];
                var surv: f64 = 1.0;
                var exp_toks: f64 = 1.0;
                for (0..h.len) |j| {
                    surv *= @as(f64, hc[j]);
                    exp_toks += surv;
                    const k = j + 1;
                    const cost = if (k < costs.len) costs[k] else 58.0 + 18.0 * @as(f64, @floatFromInt(k));
                    const tps = exp_toks / cost;
                    if (tps > best_tps) {
                        best_tps = tps;
                        best_k = k;
                    }
                }
                take = best_k;
            } else if (conf_mode >= 10 and conf_mode <= 99 and h.len > 0) {
                const thr: f64 = @as(f64, @floatFromInt(conf_mode)) / 100.0;
                var surv: f64 = 1.0;
                take = 0;
                for (0..h.len) |j| {
                    surv *= @as(f64, hc[j]);
                    if (surv < thr) break;
                    take = j + 1;
                }
            }
            @memcpy(toks[1..][0..take], h[0..take]);
            n = 1 + take;
        }
        try g.follow.window(e, &.{.{ .slot = 0, .tokens = toks[0..n] }}, &out);
        gpu += e.gpu_ms;
        var kept: u32 = 1;
        while (kept < n and out[kept - 1] == toks[kept]) kept += 1;
        try g.follow.keep(e, 0, kept);
        try reply.appendSlice(a, out[0..kept]);
        rounds += 1;
        drafted += n - 1;
        landed += kept - 1;
        if (depth > 0) {
            // If n-gram already has a hit for the new tail, pass depth=0 to update MTP KV cache at zero lm_head cost!
            var peek: [15]u32 = undefined;
            const next_d: u32 = if (ngram_max > 0 and ngramLookup(prompt, reply.items, ngram_max, &peek) > 0) 0 else depth;
            try g.follow.draft(e, &.{.{ .slot = 0, .prompt = false, .follow = out[0..kept], .depth = next_d }});
        }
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

fn timeOp(q: mtl.Queue, reps: usize, ctx: anytype, comptime f: anytype) !f64 {
    var ms: [64]f64 = undefined;
    const n = @min(reps, 64);
    for (0..3) |_| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        try f(ctx, enc);
        enc.end();
        cb.commit();
        cb.wait();
    }
    for (0..n) |i| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = q.commandBuffer();
        const enc = cb.compute(.concurrent);
        try f(ctx, enc);
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.debug.print("GPU failure: {s}\n", .{msg});
            return error.GpuFailure;
        }
        ms[i] = (cb.gpuEnd() - cb.gpuStart()) * 1000.0;
    }
    std.mem.sort(f64, ms[0..n], {}, std.sort.asc(f64));
    return ms[n / 2];
}

fn profile(e: *g.engine.Engine) !void {
    const m = &e.m;
    const c = &m.c;
    const L0 = &m.layers[0];
    const L3 = &m.layers[3];
    const s = e.s;
    const q = &e.q;
    const hid = c.hidden;
    const sh_n = c.localHalves() * 128;
    var prng_s: u32 = 0x12345678;
    for (s.x.slice(f32, 16 * hid)) |*v| {
        prng_s ^= prng_s << 13;
        prng_s ^= prng_s >> 17;
        prng_s ^= prng_s << 5;
        v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(prng_s & 255)) - 128))) * 0.004;
    }
    for (q.x.slice(f32, g.gpu.prompt_rows * hid)) |*v| {
        prng_s ^= prng_s << 13;
        prng_s ^= prng_s >> 17;
        prng_s ^= prng_s << 5;
        v.* = (@as(f32, @floatFromInt(@as(i32, @intCast(prng_s & 255)) - 128))) * 0.004;
    }
    for (e.pass[0].rows.slice(g.kernels.Row, 16), 0..) |*r, i| r.* = .{ .slot = 0, .pos = 128 + @as(u32, @intCast(i)), .list = @intCast(i * c.i_topk) };
    for (q.rows.slice(g.kernels.Row, g.gpu.prompt_rows), 0..) |*r, i| r.* = .{ .slot = 0, .pos = @intCast(i), .list = @intCast(i * c.i_topk) };
    var s0 = s;
    s0.rows = e.pass[0].rows;
    const Ctx = struct { m: *g.model.Model, L: *const g.layer.Layer, s: *const g.gpu.Scratch, q: *const g.gpu.Prompt, rows: u32 };

    std.debug.print("\n=== DECODE PROFILE (pos=128) ===\n", .{});
    for ([_]u32{ 1, 2, 3, 4, 8, 12 }) |rows| {
        const c0: Ctx = .{ .m = m, .L = L0, .s = &s0, .q = q, .rows = rows };
        const c3: Ctx = .{ .m = m, .L = L3, .s = &s0, .q = q, .rows = rows };
        const t_l0_attn = try timeOp(e.queue, 15, c0, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer.attention(&x.m.K, x.L, x.s, enc, &x.m.c, x.rows, 128 + x.rows, null, .{ .buf = x.s.x }, .{ .buf = x.s.y });
            }
        }.run);
        const t_l0_mlp = try timeOp(e.queue, 15, c0, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer.denseMlp(&x.m.K, x.L, x.s, enc, &x.m.c, x.rows, .{ .buf = x.s.x }, .{ .buf = x.s.y });
            }
        }.run);
        const t_l3_attn = try timeOp(e.queue, 15, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer.attention(&x.m.K, x.L, x.s, enc, &x.m.c, x.rows, 128 + x.rows, null, .{ .buf = x.s.x }, .{ .buf = x.s.y });
            }
        }.run);
        const t_route = try timeOp(e.queue, 15, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer.route(&x.m.K, x.L, x.s, enc, &x.m.c, x.rows, .{ .buf = x.s.x }, null, null);
            }
        }.run);
        const t_moe_fast = try timeOp(e.queue, 15, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                const om = &(x.L.tfq5.?);
                try g.layer.tf5f.encodeDecodeFast(
                    &x.m.K.tfq5_fast,
                    enc,
                    om.layer,
                    .{ .buf = x.s.x },
                    x.m.c.hidden,
                    .{ .buf = x.s.route[0] },
                    x.m.c.topk,
                    .{ .buf = x.s.route[1] },
                    .{ .buf = x.s.y },
                    .{ .tiles = .{ .buf = x.s.moe_jobs }, .dispatch = .{ .buf = x.s.dispatch }, .partials = .{ .buf = x.s.partial }, .act = .{ .buf = x.s.act } },
                    x.rows,
                    x.m.c.topk,
                    .swiglu_plain,
                    0.0,
                    0.0,
                    true,
                );
            }
        }.run);
        const t_shared = try timeOp(e.queue, 15, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                const mm = x.L.w.mlp.moe;
                const sn = x.m.c.localHalves() * 128;
                try g.layer.linear(&x.m.K, x.L, enc, mm.sh_gate.?, x.L.groups[g.layer.Layer.gate_g], .{ .buf = x.s.x }, x.m.c.hidden, .{ .buf = x.s.rot }, .{ .buf = x.s.gu }, 2 * sn, x.rows);
                try g.layer.linear(&x.m.K, x.L, enc, mm.sh_up.?, x.L.groups[g.layer.Layer.up_g], .{ .buf = x.s.x }, x.m.c.hidden, .{ .buf = x.s.rot }, .{ .buf = x.s.gu, .off = sn * 4 }, 2 * sn, x.rows);
                enc.barrier();
                g.kernels.siluMul(&x.m.K.k, enc, .{ .buf = x.s.gu }, .{ .width = sn, .x_stride = 2 * sn, .y_stride = sn }, .{ .buf = x.s.arot }, x.rows);
                enc.barrier();
                try g.layer.linear(&x.m.K, x.L, enc, mm.sh_down.?, x.L.groups[g.layer.Layer.down_g], .{ .buf = x.s.arot }, sn, .{ .buf = x.s.rot }, .{ .buf = x.s.y }, x.m.c.hidden, x.rows);
            }
        }.run);
        const t_moe_all = try timeOp(e.queue, 15, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer.moeTfq5(&x.m.K, x.L, x.s, enc, &x.m.c, x.rows, .{ .buf = x.s.y });
            }
        }.run);
        const t_head = try timeOp(e.queue, 15, c0, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try x.m.pick(enc, .{ .buf = x.s.x }, x.rows, .{ .buf = x.s.route[0] });
            }
        }.run);
        const t_dhead = try timeOp(e.queue, 15, c0, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try x.m.pickDraft(enc, .{ .buf = x.s.x }, x.rows, .{ .buf = x.s.route[0] });
            }
        }.run);
        const proj78 = 3.0 * (t_l0_attn + t_l0_mlp) + 75.0 * (t_l3_attn + t_moe_all) + t_head;
        std.debug.print("rows={d}: L0(attn={d:.3} mlp={d:.3}) L3(attn={d:.3} moe_all={d:.3} [route={d:.3} moe={d:.3} sh={d:.3}]) lm_head={d:.3} (q4={d:.3}) => 78L={d:.1} ms ({d:.1} ms attn, {d:.1} ms moe_all, {d:.1} ms head)\n", .{
            rows,                               t_l0_attn,        t_l0_mlp, t_l3_attn, t_moe_all, t_route, t_moe_fast, t_shared, t_head, t_dhead, proj78,
            3.0 * t_l0_attn + 75.0 * t_l3_attn, 75.0 * t_moe_all, t_head,
        });
        if (rows == 1) {
            const CtxSk = struct { x: Ctx, sk: u32 };
            const t_px = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const om = &(x.L.tfq5.?);
                    const params: g.layer.tf5f.FastParams = .{ .rows = 1, .dims = om.layer.dims, .inter = om.layer.inter, .experts = om.layer.num_experts, .top_k = x.m.c.topk, .pick_stride = x.m.c.topk, .out_slot_stride = x.m.c.topk, .act_mode = 1, .param0 = 0, .param1 = 0, .x_stride = x.m.c.hidden, .flags = 7, .split_k_gu = 8, .split_k_dn = 4, .add_to_out = 1, .tile_base = 0 };
                    enc.setPipeline(x.m.K.tfq5_fast.prep_x);
                    enc.setBuffer(x.s.x, 0, 0);
                    enc.setBuffer(om.layer.su_sv.buf, om.layer.su_sv.off, 1);
                    enc.setBuffer(om.layer.metas.buf, om.layer.metas.off, 2);
                    enc.setBuffer(x.s.route[0], 0, 3);
                    enc.setBuffer(x.s.partial, 18 << 20, 4);
                    enc.setValue(params, 5);
                    enc.dispatchGroups(.{ .width = om.layer.dims >> 7, .height = x.m.c.topk }, .{ .width = 32 });
                }
            }.run);
            for ([_]u32{ 2, 4, 8 }) |sk| {
                const t_gu = try timeOp(e.queue, 15, CtxSk{ .x = c3, .sk = sk }, struct {
                    fn run(cs: CtxSk, enc: mtl.ComputeEncoder) !void {
                        const om = &(cs.x.L.tfq5.?);
                        const params: g.layer.tf5f.FastParams = .{ .rows = 1, .dims = om.layer.dims, .inter = om.layer.inter, .experts = om.layer.num_experts, .top_k = cs.x.m.c.topk, .pick_stride = cs.x.m.c.topk, .out_slot_stride = cs.x.m.c.topk, .act_mode = 1, .param0 = 0, .param1 = 0, .x_stride = cs.x.m.c.hidden, .flags = 7, .split_k_gu = cs.sk, .split_k_dn = 4, .add_to_out = 1, .tile_base = 0 };
                        enc.setPipeline(cs.x.m.K.tfq5_fast.gu_d1.pick(om.layer));
                        enc.setBuffer(om.layer.words.buf, om.layer.words.off, 0);
                        enc.setBuffer(om.layer.scales.buf, om.layer.scales.off, 1);
                        enc.setBuffer(om.layer.metas.buf, om.layer.metas.off, 2);
                        enc.setBuffer(om.layer.lut_fp16.buf, om.layer.lut_fp16.off, 3);
                        enc.setBuffer(cs.x.s.partial, 18 << 20, 4);
                        enc.setBuffer(cs.x.s.route[0], 0, 5);
                        enc.setBuffer(cs.x.s.partial, 0, 6);
                        enc.setValue(params, 7);
                        enc.dispatchGroups(.{ .width = (om.layer.inter >> 7) * cs.sk, .height = cs.x.m.c.topk, .depth = 2 }, .{ .width = 256 });
                    }
                }.run);
                const t_dn = try timeOp(e.queue, 15, CtxSk{ .x = c3, .sk = sk }, struct {
                    fn run(cs: CtxSk, enc: mtl.ComputeEncoder) !void {
                        const om = &(cs.x.L.tfq5.?);
                        const params: g.layer.tf5f.FastParams = .{ .rows = 1, .dims = om.layer.dims, .inter = om.layer.inter, .experts = om.layer.num_experts, .top_k = cs.x.m.c.topk, .pick_stride = cs.x.m.c.topk, .out_slot_stride = cs.x.m.c.topk, .act_mode = 1, .param0 = 0, .param1 = 0, .x_stride = cs.x.m.c.hidden, .flags = 7, .split_k_gu = 8, .split_k_dn = cs.sk, .add_to_out = 1, .tile_base = 0 };
                        enc.setPipeline(cs.x.m.K.tfq5_fast.dn_d1.pick(om.layer));
                        enc.setBuffer(om.layer.words.buf, om.layer.words.off, 0);
                        enc.setBuffer(om.layer.scales.buf, om.layer.scales.off, 1);
                        enc.setBuffer(om.layer.metas.buf, om.layer.metas.off, 2);
                        enc.setBuffer(om.layer.lut_fp16.buf, om.layer.lut_fp16.off, 3);
                        enc.setBuffer(cs.x.s.act, 0, 4);
                        enc.setBuffer(cs.x.s.route[0], 0, 5);
                        enc.setBuffer(cs.x.s.partial, 0, 6);
                        enc.setValue(params, 7);
                        enc.dispatchGroups(.{ .width = (om.layer.dims >> 7) * cs.sk, .height = cs.x.m.c.topk }, .{ .width = 256 });
                    }
                }.run);
                std.debug.print("  moe_nobar sk={d}: prep_x={d:.3}ms gu={d:.3}ms ({d:.0} GB/s) dn={d:.3}ms ({d:.0} GB/s)\n", .{ sk, t_px, t_gu, 113.5 / t_gu, t_dn, 56.75 / t_dn });
            }
        }
        if (rows == 1 or rows == 4) {
            const t_xg = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    try tf.exlr8_dense_gpu.encodeProject(&x.m.K.dg, enc, .{ .buf = x.s.x }, x.L.k.denseFor(x.L.groups[g.layer.Layer.x_g], x.rows), .{ .buf = x.s.proj }, x.rows, x.m.c.hidden, g.weights.proj_width, true);
                }
            }.run);
            const t_qb = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    try g.layer.linear(&x.m.K, x.L, enc, x.L.w.attn.q_b, x.L.groups[g.layer.Layer.q_b_g], .{ .buf = x.s.q_resid }, x.m.c.q_lora, .{ .buf = x.s.rot }, .{ .buf = x.s.q }, x.m.c.localHeads() * x.m.c.qHead(), x.rows);
                }
            }.run);
            const t_abs = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    const aa = x.L.w.attn;
                    const ma: g.kernels.MlaArgs = .{ .rows = x.rows, .heads = nh, .slot_keys = x.s.context, .proj_stride = g.weights.proj_width, .q_stride = nh * x.m.c.qHead(), .kvb = aa.kvb_w, .kvb_scale = aa.kvb_s };
                    g.kernels.absorb(&x.m.K.k, enc, .{ .buf = x.s.q }, x.L.k.bytes, .{ .buf = x.s.rows }, ma, .{ .buf = x.s.qlat }, .{ .buf = x.s.qrope }, .{ .buf = x.m.K.inv });
                }
            }.run);
            const t_att = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    const aa = x.L.w.attn;
                    const ma: g.kernels.MlaArgs = .{ .rows = x.rows, .heads = nh, .slot_keys = x.s.context, .proj_stride = g.weights.proj_width, .q_stride = nh * x.m.c.qHead(), .kvb = aa.kvb_w, .kvb_scale = aa.kvb_s };
                    g.kernels.attendFast(&x.m.K.k, enc, .{ .buf = x.s.qlat }, .{ .buf = x.s.qrope }, .{ .buf = x.s.rows }, .{ .buf = x.s.keys }, .{ .buf = x.L.cache }, ma, .{ .buf = x.s.olat });
                }
            }.run);
            const t_uv = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    try tf.exlr8_dense_gpu.encodeProject(&x.m.K.dg, enc, .{ .buf = x.s.olat }, x.L.k.denseFor(x.L.groups[g.layer.Layer.uv_g], x.rows), .{ .buf = x.s.o }, x.rows, nh * x.m.c.kv_lora, nh * x.m.c.v_dim, true);
                }
            }.run);
            const t_op = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    try g.layer.linear(&x.m.K, x.L, enc, x.L.w.attn.o, x.L.groups[g.layer.Layer.o_g], .{ .buf = x.s.o }, nh * x.m.c.v_dim, .{ .buf = x.s.rot }, .{ .buf = x.s.y }, x.m.c.hidden, x.rows);
                }
            }.run);
            const t_gured = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const om = &(x.L.tfq5.?);
                    const sc: g.layer.tf5f.DecodeScratch = .{ .tiles = .{ .buf = x.s.moe_jobs }, .dispatch = .{ .buf = x.s.dispatch }, .partials = .{ .buf = x.s.partial }, .act = .{ .buf = x.s.act } };
                    g.layer.tf5f.encodeDecodeGuReduce(&x.m.K.tfq5_fast, enc, om.layer, .{ .buf = x.s.route[0] }, x.m.c.topk, sc, x.rows, x.m.c.topk, .swiglu_plain, 0.0, 0.0);
                }
            }.run);
            const t_dnred = try timeOp(e.queue, 15, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const om = &(x.L.tfq5.?);
                    const sc: g.layer.tf5f.DecodeScratch = .{ .tiles = .{ .buf = x.s.moe_jobs }, .dispatch = .{ .buf = x.s.dispatch }, .partials = .{ .buf = x.s.partial }, .act = .{ .buf = x.s.act } };
                    g.layer.tf5f.encodeDecodeDnReduce(&x.m.K.tfq5_fast, enc, om.layer, .{ .buf = x.s.route[0] }, x.m.c.topk, .{ .buf = x.s.route[1] }, .{ .buf = x.s.y }, sc, x.rows, x.m.c.topk, false);
                }
            }.run);
            std.debug.print("  L3 pieces (r={d}): x_g={d:.3} q_b={d:.3} abs={d:.3} att={d:.3} uv_g={d:.3} o_proj={d:.3} (attn_sum={d:.3}) | gu_red={d:.3} dn_red={d:.3}\n", .{ rows, t_xg, t_qb, t_abs, t_att, t_uv, t_op, t_xg + t_qb + t_abs + t_att + t_uv + t_op, t_gured, t_dnred });
        }
    }
    _ = sh_n;

    std.debug.print("\n=== PREFILL PROFILE ===\n", .{});
    for ([_]u32{ 64, 256, 512, 1024, 2048, 4096 }) |rows| {
        const c0: Ctx = .{ .m = m, .L = L0, .s = &s0, .q = q, .rows = rows };
        const c3: Ctx = .{ .m = m, .L = L3, .s = &s0, .q = q, .rows = rows };
        const t_l0_attn = try timeOp(e.queue, 5, c0, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer_prompt.attention(&x.m.K, x.L, x.s, x.q, enc, &x.m.c, x.rows, 0, x.q.rows, .{ .buf = x.q.x }, .{ .buf = x.q.part });
            }
        }.run);
        const t_l0_mlp = try timeOp(e.queue, 5, c0, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer_prompt.denseMlp(&x.m.K, x.L, x.q, enc, &x.m.c, x.rows, .{ .buf = x.q.x }, .{ .buf = x.q.part });
            }
        }.run);
        const t_l3_attn = try timeOp(e.queue, 5, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer_prompt.attention(&x.m.K, x.L, x.s, x.q, enc, &x.m.c, x.rows, 0, x.q.rows, .{ .buf = x.q.x }, .{ .buf = x.q.part });
            }
        }.run);
        const t_route = try timeOp(e.queue, 5, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer_prompt.route(&x.m.K, x.L, x.s, x.q, enc, &x.m.c, x.rows, .{ .buf = x.q.x });
            }
        }.run);
        const t_moe = try timeOp(e.queue, 5, c3, struct {
            fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                try g.layer_prompt.moeTfq5(&x.m.K, x.L, x.q, enc, &x.m.c, x.rows, .{ .buf = x.q.x }, .{ .buf = x.q.part });
            }
        }.run);
        const proj78 = 3.0 * (t_l0_attn + t_l0_mlp) + 75.0 * (t_l3_attn + t_moe);
        std.debug.print("rows={d}: L0(attn={d:.2} mlp={d:.2}) L3(attn={d:.2} moe_all={d:.2} [route={d:.2}]) => 78L={d:.1} ms ({d:.1} tok/s; attn={d:.1}ms moe_all={d:.1}ms)\n", .{
            rows,                               t_l0_attn,    t_l0_mlp, t_l3_attn, t_moe, t_route, proj78, @as(f64, @floatFromInt(rows)) * 1000.0 / proj78,
            3.0 * t_l0_attn + 75.0 * t_l3_attn, 75.0 * t_moe,
        });
        if (rows == 512 or rows == 2048 or rows == 4096) {
            const p_xg = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    if (x.q.w_bf16) |wb| {
                        try g.layer.pp.encodeDenseM4(&x.m.K.pp, enc, .{ .buf = x.q.x }, x.L.k.dense(x.L.groups[g.layer.Layer.x_g]), .{ .buf = x.q.proj }, .{ .buf = x.q.rot }, .{ .buf = wb }, x.rows, x.m.c.hidden, g.weights.proj_width, true);
                    } else {
                        try g.layer.pp.encodeDense(&x.m.K.pp, enc, .{ .buf = x.q.x }, x.L.k.dense(x.L.groups[g.layer.Layer.x_g]), .{ .buf = x.q.proj }, x.rows, x.m.c.hidden, g.weights.proj_width, true);
                    }
                }
            }.run);
            const p_qb = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    try g.layer_prompt.linearM4(&x.m.K, x.L, x.q, enc, x.L.w.attn.q_b, x.L.groups[g.layer.Layer.q_b_g], .{ .buf = x.q.q_resid }, x.m.c.q_lora, .{ .buf = x.q.qq }, x.m.c.localHeads() * x.m.c.qHead(), x.rows);
                }
            }.run);
            const p_uv = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    const ma: g.kernels.MlaArgs = .{ .rows = x.rows, .heads = nh, .slot_keys = x.s.context, .proj_stride = g.weights.proj_width, .q_stride = nh * x.m.c.qHead(), .kvb = x.L.w.attn.kvb_w, .kvb_scale = x.L.w.attn.kvb_s };
                    if (x.m.K.k.has_nax) {
                        g.kernels.uvM4(&x.m.K.k, enc, .{ .buf = x.q.olat }, .{ .buf = x.q.w_bf16.? }, ma, .{ .buf = x.q.o }, false);
                    } else {
                        try g.layer.pp.encodeDense(&x.m.K.pp, enc, .{ .buf = x.q.olat }, x.L.k.dense(x.L.groups[g.layer.Layer.uv_g]), .{ .buf = x.q.o }, x.rows, nh * x.m.c.kv_lora, nh * x.m.c.v_dim, true);
                    }
                }
            }.run);
            const p_op = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    const w_uv_bytes = @as(usize, nh) * x.m.c.v_dim * x.m.c.kv_lora * 2;
                    const to_proj = x.L.k.dense(x.L.groups[g.layer.Layer.o_g]);
                    if (x.q.w_bf16) |wb| {
                        if (g.layer.pp.m4I8Ready(&x.m.K.pp, to_proj, .{ .buf = x.q.rot }, .{ .buf = wb, .off = w_uv_bytes }, x.rows)) {
                            g.layer.pp.encodeDenseM4I8Run(&x.m.K.pp, enc, to_proj, .{ .buf = x.q.rot }, .{ .buf = wb, .off = w_uv_bytes }, .{ .buf = x.q.part }, x.rows, x.m.c.hidden, true);
                        } else {
                            g.layer.pp.encodeDenseM4Run(&x.m.K.pp, enc, to_proj, .{ .buf = x.q.rot }, .{ .buf = wb, .off = w_uv_bytes }, .{ .buf = x.q.part }, x.rows, x.m.c.hidden, true);
                        }
                    } else {
                        try g.layer_prompt.linearM4(&x.m.K, x.L, x.q, enc, x.L.w.attn.o, x.L.groups[g.layer.Layer.o_g], .{ .buf = x.q.o }, nh * x.m.c.v_dim, .{ .buf = x.q.part }, x.m.c.hidden, x.rows);
                    }
                }
            }.run);
            const p_sh = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const mm = x.L.w.mlp.moe;
                    const sn = x.m.c.localHalves() * 128;
                    try g.layer_prompt.linearM4(&x.m.K, x.L, x.q, enc, mm.sh_gate.?, x.L.groups[g.layer.Layer.gate_g], .{ .buf = x.q.x }, x.m.c.hidden, .{ .buf = x.q.gu }, 2 * sn, x.rows);
                    enc.barrier();
                    try g.layer_prompt.linearM4(&x.m.K, x.L, x.q, enc, mm.sh_up.?, x.L.groups[g.layer.Layer.up_g], .{ .buf = x.q.x }, x.m.c.hidden, .{ .buf = x.q.gu, .off = sn * 4 }, 2 * sn, x.rows);
                    enc.barrier();
                    g.kernels.siluMul(&x.m.K.k, enc, .{ .buf = x.q.gu }, .{ .width = sn, .x_stride = 2 * sn, .y_stride = sn }, .{ .buf = x.q.arot }, x.rows);
                    enc.barrier();
                    try g.layer_prompt.linearM4(&x.m.K, x.L, x.q, enc, mm.sh_down.?, x.L.groups[g.layer.Layer.down_g], .{ .buf = x.q.arot }, sn, .{ .buf = x.q.part }, x.m.c.hidden, x.rows);
                }
            }.run);
            const p_abs = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    const ma: g.kernels.MlaArgs = .{ .rows = x.rows, .heads = nh, .slot_keys = x.s.context, .proj_stride = g.weights.proj_width, .q_stride = nh * x.m.c.qHead(), .kvb = x.L.w.attn.kvb_w, .kvb_scale = x.L.w.attn.kvb_s };
                    if (x.m.K.k.has_nax) {
                        g.kernels.absorbM4(&x.m.K.k, enc, .{ .buf = x.q.qq }, .{ .buf = x.q.w_bf16.? }, .{ .buf = x.q.rows }, ma, .{ .buf = x.q.z }, .{ .buf = x.m.K.inv });
                    } else {
                        g.kernels.absorbNax(&x.m.K.k, enc, .{ .buf = x.q.qq }, x.L.k.bytes, .{ .buf = x.q.rows }, ma, .{ .buf = x.q.z }, .{ .buf = x.q.arot }, .{ .buf = x.m.K.inv });
                    }
                }
            }.run);
            const p_att = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const nh = x.m.c.localHeads();
                    const ma: g.kernels.MlaArgs = .{ .rows = x.rows, .heads = nh, .slot_keys = x.s.context, .proj_stride = g.weights.proj_width, .q_stride = nh * x.m.c.qHead(), .kvb = x.L.w.attn.kvb_w, .kvb_scale = x.L.w.attn.kvb_s };
                    if (x.rows >= 768 and x.rows <= 2048 and (nh % 32 == 0)) {
                        g.kernels.attendM4(&x.m.K.k, enc, .{ .buf = x.q.z }, .{ .buf = x.q.rows }, .{ .buf = x.L.cache }, ma, .{ .buf = x.q.olat });
                    } else if (x.rows > 2048 and (nh % 32 == 0)) {
                        g.kernels.attendM4Range(&x.m.K.k, enc, .{ .buf = x.q.z }, .{ .buf = x.q.rows }, .{ .buf = x.L.cache }, ma, .{ .buf = x.q.olat }, 0, 2048);
                        g.kernels.attendNaxRange(&x.m.K.k, enc, .{ .buf = x.q.z }, .{ .buf = x.q.arot }, .{ .buf = x.q.rows }, .{ .buf = x.q.keys }, .{ .buf = x.L.cache }, ma, .{ .buf = x.q.olat }, 2048, x.rows - 2048);
                    } else {
                        g.kernels.attendNax(&x.m.K.k, enc, .{ .buf = x.q.z }, .{ .buf = x.q.arot }, .{ .buf = x.q.rows }, .{ .buf = x.q.keys }, .{ .buf = x.L.cache }, ma, .{ .buf = x.q.olat });
                    }
                }
            }.run);
            const p_prep = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const om = &(x.L.tfq5.?);
                    try g.layer.tf5f.encodePromptNaxPrep(&x.m.K.tfq5_fast, enc, om.layer, .{ .buf = x.q.x }, x.m.c.hidden, .{ .buf = x.q.pick }, x.m.c.topk, .{ .meta = .{ .buf = x.q.members }, .tiles = .{ .buf = x.q.jobs }, .dispatch = .{ .buf = x.q.dispatch }, .xrot_dn = .{ .buf = x.q.z }, .gu = .{ .buf = x.q.gu }, .act_rot = .{ .buf = x.q.act } }, x.rows, x.m.c.topk);
                }
            }.run);
            const p_nax_gu = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const om = &(x.L.tfq5.?);
                    var params: g.layer.tf5f.FastParams = .{ .rows = x.rows, .dims = om.layer.dims, .inter = om.layer.inter, .experts = om.layer.num_experts, .top_k = x.m.c.topk, .pick_stride = x.m.c.topk, .out_slot_stride = x.m.c.topk, .act_mode = 1, .param0 = 0, .param1 = 0, .x_stride = om.layer.dims, .flags = 7, .split_k_gu = 1, .split_k_dn = 1, .add_to_out = 1, .tile_base = 0 };
                    for (0..6) |b| {
                        const tpg: usize = if (!x.m.K.tfq5_fast.has_nax) 256 else if (b == 5) 768 else if (b >= 3) 512 else 384;
                        params.tile_base = @intCast(b * 512);
                        enc.setPipeline(x.m.K.tfq5_fast.nax_gu[b].pick(om.layer));
                        inline for (.{ om.layer.words, om.layer.scales }, 0..) |r, idx| enc.setBuffer(r.buf, r.off, idx);
                        enc.setBuffer(x.q.dispatch, 0, 2);
                        inline for (.{ om.layer.metas, om.layer.lut_fp16 }, 3..) |r, idx| enc.setBuffer(r.buf, r.off, idx);
                        inline for (.{ x.q.z, x.q.jobs, x.q.gu }, 5..) |buf, idx| enc.setBuffer(buf, 0, idx);
                        enc.setValue(params, 8);
                        enc.dispatchIndirect(x.q.dispatch, b * 32, .{ .width = tpg });
                    }
                }
            }.run);
            const p_nax_dn = try timeOp(e.queue, 5, c3, struct {
                fn run(x: Ctx, enc: mtl.ComputeEncoder) !void {
                    const om = &(x.L.tfq5.?);
                    var params: g.layer.tf5f.FastParams = .{ .rows = x.rows, .dims = om.layer.dims, .inter = om.layer.inter, .experts = om.layer.num_experts, .top_k = x.m.c.topk, .pick_stride = x.m.c.topk, .out_slot_stride = x.m.c.topk, .act_mode = 1, .param0 = 0, .param1 = 0, .x_stride = om.layer.dims, .flags = 7, .split_k_gu = 1, .split_k_dn = 1, .add_to_out = 1, .tile_base = 0 };
                    for (0..6) |b| {
                        const tpg: usize = if (!x.m.K.tfq5_fast.has_nax) 256 else if (b == 5) 768 else if (b >= 3) 512 else 384;
                        params.tile_base = @intCast(b * 512);
                        enc.setPipeline(x.m.K.tfq5_fast.nax_dn[b].pick(om.layer));
                        inline for (.{ om.layer.words, om.layer.scales }, 0..) |r, idx| enc.setBuffer(r.buf, r.off, idx);
                        enc.setBuffer(x.q.dispatch, 0, 2);
                        inline for (.{ om.layer.metas, om.layer.lut_fp16 }, 3..) |r, idx| enc.setBuffer(r.buf, r.off, idx);
                        inline for (.{ x.q.act, x.q.jobs, x.q.z }, 5..) |buf, idx| enc.setBuffer(buf, 0, idx);
                        enc.setValue(params, 8);
                        enc.dispatchIndirect(x.q.dispatch, b * 32 + 16, .{ .width = tpg });
                    }
                }
            }.run);
            const ds = q.dispatch.slice(u32, 48);
            std.debug.print("  L3 prefill pieces (r={d}): x_g={d:.2} q_b={d:.2} abs={d:.2} att={d:.2} uv_g={d:.2} o_proj={d:.2} | sh={d:.2} prep={d:.2} gu={d:.2} dn={d:.2} (t16={d} t32={d} t64={d} t96={d} t128={d} t256={d})\n", .{ rows, p_xg, p_qb, p_abs, p_att, p_uv, p_op, p_sh, p_prep, p_nax_gu, p_nax_dn, ds[1], ds[9], ds[17], ds[25], ds[33], ds[41] });
        }
    }
}
