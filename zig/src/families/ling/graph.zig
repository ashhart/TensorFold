//! Ling-3.1-flash TP=1 layer graph on CUDA: launched kernels, shared block launches, and derived weights.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const weights = @import("weights.zig");

pub const glue = glm.glue;
pub const kda = cuda.kda;
pub const latent = glm.latent;
pub const ops = @import("ops.zig");
const Proj = weights.Proj;
const Config = @import("config.zig").Config;

/// Every module the graph launches from: GLM's glue, KDA and ops, the lane formats, the grouped experts, our glue.
pub const Modules = struct {
    mods: [5]cuda.Module, // glm_glue, glm_kda, glm_ops, experts (the plan kernels), ling_glue
    glue: glue.Kernels,
    ling: ops.Kernels, // the shared moe_glue and mla images, and ling_act (Ling's SwiGLU order)
    kda: kda.Kernels,
    lane: cuda.qmmf.Lane,
    prompt: cuda.nvfp4.Prompt,
    router: cuda.grouped.Router,
    copy_rows: cuda.Function,
    add_i32: cuda.Function,
    add: cuda.Function,
    reduce: cuda.Function,
    reduce_add: cuda.Function,
    ep_filter: cuda.Function,
    combine: cuda.Function,
    pattn: cuda.Function, // tf_ling_pattn: MLA prompt rows in the expanded form
    csa_update_keys: cuda.Function,
    csa_score: cuda.Function,
    csa_topk_expand: cuda.Function,
    dspark_kv_write: cuda.Function,
    dspark_mla_attn: cuda.Function,
    dspark_mla_merge: cuda.Function,
    dspark_markov_top1: cuda.Function,
    dspark_pick_merge: cuda.Function,
    dspark_conf: cuda.Function,
    mrope: cuda.Function,
    splice_rows: cuda.Function,
    fq2_rot_in: cuda.Function,
    fq2_pack: cuda.Function,
    fq2_gu_c7: cuda.Function,
    fq2_gu_any: cuda.Function,
    fq2_gu_epi: cuda.Function,
    fq2_dn_c7: cuda.Function,
    fq2_dn_any: cuda.Function,
    fq2_dn_epi: cuda.Function,
    fq2_combine: cuda.Function,
    rmsnorm_2560: cuda.Function,
    mask_vocab: cuda.Function,
    bikda: cuda.Function,
    llada3_shortlist: cuda.Function,
    fp8_experts: cuda.experts.Fp8Experts,
    bf16_experts: cuda.experts.Bf16Experts,
    x3: *Exl3,

    /// Shared EXL3 kernels, heap-held (grouped view points to them): dense rows and grouped experts.
    pub const Exl3 = struct {
        dense: cuda.exl3.Dense,
        experts: cuda.exl3_experts.Experts,
        grouped: cuda.exl3_grouped.Grouped,
        tiles: ?cuda.exl3.Dense, // prompt rows' projections on the tensor-core tiles
    };

    pub fn load(d: *const cuda.Driver, ctx: *const cuda.Context) !Modules {
        const k = cuda.kernels;
        var m: Modules = undefined;
        var n: usize = 0;
        errdefer for (m.mods[0..n]) |*x| x.unload();
        for (&m.mods, [_][]const u8{ k.glm_glue, k.glm_kda, k.glm_ops, k.experts, @import("ling_fatbins.zig").ling_glue }) |*x, image| {
            x.* = try cuda.Module.load(d, image);
            n += 1;
        }
        m.glue = try glue.Kernels.load(m.mods[0]);
        m.kda = try kda.Kernels.load(m.mods[1]);
        m.copy_rows = try m.mods[4].function("tf_ling_copy_rows");
        m.add_i32 = try m.mods[2].function("tf_glm_add_i32");
        m.router = try cuda.grouped.Router.resolve(m.mods[3]);
        m.add = try m.mods[4].function("tf_ling_add");
        m.reduce = try m.mods[4].function("tf_ling_reduce");
        m.reduce_add = try m.mods[4].function("tf_ling_reduce_add");
        m.ep_filter = try m.mods[4].function("tf_ling_ep_filter");
        m.combine = try m.mods[4].function("tf_ling_combine");
        m.pattn = try m.mods[4].function("tf_ling_pattn");
        try m.pattn.allowDynamicShared(@import("block_mla_prompt.zig").smem);
        m.csa_update_keys = try m.mods[4].function("tf_ling_csa_update_keys");
        m.csa_score = try m.mods[4].function("tf_ling_csa_score");
        m.csa_topk_expand = try m.mods[4].function("tf_ling_csa_topk_expand");
        m.dspark_kv_write = try m.mods[4].function("tf_ling_dspark_kv_ring_write");
        m.dspark_mla_attn = try m.mods[4].function("tf_ling_dspark_mla_attn");
        m.dspark_mla_merge = try m.mods[4].function("tf_ling_dspark_mla_merge");
        m.dspark_markov_top1 = try m.mods[4].function("tf_ling_dspark_markov_top1");
        m.dspark_pick_merge = try m.mods[4].function("tf_ling_dspark_pick_merge");
        m.dspark_conf = try m.mods[4].function("tf_ling_dspark_conf");
        m.mrope = try m.mods[4].function("tf_ling_mrope");
        m.splice_rows = try m.mods[4].function("tf_ling_splice_rows");
        m.fq2_rot_in = try m.mods[4].function("tf_ling_fitq2_rot_in");
        m.fq2_pack = try m.mods[4].function("tf_ling_fitq2_moe_pack");
        m.fq2_gu_c7 = try m.mods[4].function("tf_ling_fitq2_moe_gu_c7");
        m.fq2_gu_any = try m.mods[4].function("tf_ling_fitq2_moe_gu_any");
        m.fq2_gu_epi = try m.mods[4].function("tf_ling_fitq2_moe_gu_epilogue");
        m.fq2_dn_c7 = try m.mods[4].function("tf_ling_fitq2_moe_dn_c7");
        m.fq2_dn_any = try m.mods[4].function("tf_ling_fitq2_moe_dn_any");
        m.fq2_dn_epi = try m.mods[4].function("tf_ling_fitq2_moe_dn_epilogue");
        m.fq2_combine = try m.mods[4].function("tf_ling_fitq2_combine");
        m.rmsnorm_2560 = try m.mods[4].function("tf_ling_rmsnorm_2560");
        m.mask_vocab = try m.mods[4].function("tf_ling_mask_vocab");
        m.bikda = try m.mods[4].function("tf_ling_bikda");
        m.llada3_shortlist = try m.mods[4].function("tf_ling_llada3_shortlist");
        m.ling = try ops.Kernels.load(d);
        errdefer m.ling.unload();
        m.lane = try cuda.qmmf.Lane.load(d, @intCast(try ctx.attribute(.compute_capability_major)));
        errdefer m.lane.unload();
        m.prompt = try cuda.nvfp4.Prompt.load(d);
        errdefer m.prompt.unload();
        const sms: usize = @intCast(try ctx.attribute(.multiprocessor_count));
        m.fp8_experts = try cuda.experts.Fp8Experts.load(d, sms);
        errdefer m.fp8_experts.unload();
        m.bf16_experts = try cuda.experts.Bf16Experts.load(d, sms);
        errdefer m.bf16_experts.unload();
        const x3 = try std.heap.page_allocator.create(Exl3);
        errdefer std.heap.page_allocator.destroy(x3);
        x3.dense = try cuda.exl3.Dense.load(d);
        errdefer x3.dense.unload();
        x3.experts = try cuda.exl3_experts.Experts.load(d);
        errdefer x3.experts.unload();
        x3.grouped = .{ .d = d, .kernels = &x3.experts };
        x3.tiles = try cuda.exl3.Dense.load(d);
        x3.tiles.?.implementation = .tiles;
        m.x3 = x3;
        return m;
    }

    pub fn deinit(m: *Modules) void {
        for (&m.mods) |*x| x.unload();
        m.ling.unload();
        m.lane.unload();
        m.prompt.unload();
        m.bf16_experts.unload();
        m.fp8_experts.unload();
        m.x3.grouped.deinit();
        m.x3.experts.unload();
        if (m.x3.tiles) |*t| t.unload();
        m.x3.dense.unload();
        std.heap.page_allocator.destroy(m.x3);
        m.* = undefined;
    }

    pub fn set(m: *const Modules) glue.Set {
        return .{ .glue = &m.glue };
    }

    /// Every lane format's decode rows; nvfp4 prompt rows on the prompt GEMM; EXL3 on main's shared Dense.
    pub fn linear(m: *const Modules) cuda.qlinear.Linear {
        return .{ .lane = &m.lane, .nvfp4_prompt = &m.prompt, .exl3 = &m.x3.dense };
    }

    /// linear(), but EXL3 prompt rows on main's tensor-core tiles (exl3.md, Prompts).
    pub fn promptLinear(m: *const Modules) cuda.qlinear.Linear {
        return .{ .lane = &m.lane, .nvfp4_prompt = &m.prompt, .exl3 = if (m.x3.tiles != null) &m.x3.tiles.? else &m.x3.dense };
    }

    pub fn grouped(m: *const Modules) cuda.experts.Grouped {
        return .{ .exl3 = &m.x3.grouped, .fp8g = &m.fp8_experts, .bf16 = &m.bf16_experts };
    }
};

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

/// One forward's launches: the modules, the stream, prompt or decode kernels, the lane's split-K partials.
pub const Ops = struct {
    m: *const Modules,
    s: cuda.Stream,
    prompt: bool,
    part: u64,
    kda_wide: bool = true, // decode windows on KDA's three-kernel chain (bit-equal to the fused one, faster)
    // > 0: every MLA attention call runs this many chunks (a graph's; trailing ones merge as nothing)
    nch_fix: usize = 0,
    // > 0: CSA score grid width in blocks (a graph's; unused blocks past n_complete return immediately)
    csa_blks_fix: usize = 0,

    pub fn set(o: Ops) glue.Set {
        return o.m.set();
    }

    /// out [rows][n] bf16 = x rows (`ldx` apart) through `w` in whatever format it loaded.
    pub fn mm(o: Ops, w: Proj, x: u64, ldx: usize, rows: usize, out: u64) !void {
        const in: cuda.qlinear.Rows = .{ .x = x, .ldx = ldx, .part = o.part };
        if (o.prompt) return o.m.promptLinear().prompt(o.s, w, in, out, rows) catch |err| switch (err) {
            // a matrix the tiles refuse: 128-row blocks
            error.CandidateFormat => o.m.linear().prompt(o.s, w, in, out, rows),
            else => err,
        };
        return o.m.linear().decode(o.s, w, in, out, rows);
    }

    /// Bytes [rows][row_bytes] from rows `src_pitch` apart into rows `dst_pitch` apart, as they are.
    pub fn copy(o: Ops, src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, rows: usize, row_bytes: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ src, @as(c_longlong, @intCast(src_pitch)), dst, @as(c_longlong, @intCast(dst_pitch)), @as(c_int, @intCast(rows)), @as(c_int, @intCast(row_bytes)) }) |v| a.add(v);
        try cuda.launch.launch(o.m.copy_rows, .{ .grid = .{ .x = cdiv(row_bytes, 256 * 16), .y = @intCast(@max(1, @min(rows, 65535))) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// A projection into columns col0 .. col0 + n of rows `stride` wide (bf16), through `tmp`.
    pub fn mmCols(o: Ops, w: Proj, x: u64, ldx: usize, rows: usize, tmp: u64, dst: u64, stride: usize, col0: usize) !void {
        const n = w.outputs();
        try o.mm(w, x, ldx, rows, tmp);
        try o.copy(tmp, n * 2, dst + col0 * 2, stride * 2, rows, n * 2);
    }

    /// out = bf16(x + y), n bf16 elements; out may alias either.
    pub fn add(o: Ops, x: u64, y: u64, out: u64, n: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ x, y, out, @as(i64, @intCast(n)) }) |v| a.add(v);
        try cuda.launch.launch(o.m.add, .{ .grid = .{ .x = cdiv(n, 256) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// BF16 RMSNorm on width d: delegates 2560 to ling_glue's tf_ling_rmsnorm_2560, else glue.rmsnorm.
    pub fn rmsnorm(o: Ops, x: u64, x_stride: usize, w: u64, out: u64, o_stride: usize, eps: f32, rows: usize, d: usize) !void {
        if (d == 2560) {
            if (rows == 0) return;
            var a: cuda.Args = .{};
            inline for (.{ x, @as(i64, @intCast(x_stride)), w, out, @as(i64, @intCast(o_stride)), eps }) |v| a.add(v);
            return cuda.launch.launch(o.m.rmsnorm_2560, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, o.s, &a);
        }
        return glue.rmsnorm(o.set(), o.s, x, x_stride, w, out, o_stride, null, eps, rows, d);
    }

    /// Mask [valid_vocab, vocab) and optional mask_token to BF16 -inf (0xFF80) in logits [rows][vocab].
    pub fn maskVocab(o: Ops, logits: u64, rows: usize, vocab: usize, valid_vocab: usize, mask_token: ?u32) !void {
        if (rows == 0 or vocab == 0) return;
        if (valid_vocab > vocab) return error.BadVocabMask;
        if (mask_token) |mt| if (mt >= vocab) return error.BadVocabMask;
        const tail = vocab - valid_vocab;
        const has_mask: usize = if (mask_token != null) 1 else 0;
        const n = tail + has_mask;
        if (n == 0) return;
        const mt_i64: i64 = if (mask_token) |mt| @intCast(mt) else -1;
        var a: cuda.Args = .{};
        inline for (.{ logits, @as(i64, @intCast(rows)), @as(i64, @intCast(vocab)), @as(i64, @intCast(valid_vocab)), mt_i64 }) |v| a.add(v);
        try cuda.launch.launch(o.m.mask_vocab, .{ .grid = .{ .x = cdiv(n, 256), .y = @intCast(rows) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// Read-only LLaDA3 2-pass BiKDA preview over `rows` (1..16) without mutating committed KDA state.
    pub fn bikda(o: Ops, heads: usize, p: u64, p_stride: usize, b_off: usize, a_in: u64, a_stride: usize, g_in: u64, g_stride: usize, cs: u64, cw_l: u64, cw_r: u64, state_in: u64, a_log: u64, dt_bias: u64, norm_w: u64, eps: f32, lower: f32, rows: usize, out: u64) !void {
        if (heads == 0 or rows == 0 or rows > 16 or cw_r == 0) return error.BadBikdaArgs;
        var args: cuda.Args = .{};
        inline for (.{ @as(c_int, @intCast(heads)), p, @as(c_int, @intCast(p_stride)), @as(c_int, @intCast(b_off)), a_in, @as(c_int, @intCast(a_stride)), g_in, @as(c_int, @intCast(g_stride)), cs, cw_l, cw_r, state_in, a_log, dt_bias, norm_w, eps, lower, @as(c_int, @intCast(rows)), out }) |v| args.add(v);
        try cuda.launch.launch(o.m.bikda, .{ .grid = .{ .x = @intCast(heads) }, .block = .{ .x = 256 } }, o.s, &args);
    }

    /// LLaDA3 TVCE top-20 shortlist + full-vocab logsumexp over BF16 logits [rows][vocab].
    pub fn llada3Shortlist(o: Ops, logits: u64, out_ids: u64, out_lp: u64, rows: usize, vocab: usize) !void {
        if (rows == 0 or vocab < 512 or (vocab & 255) != 0) return error.BadVocabMask;
        var args: cuda.Args = .{};
        inline for (.{ logits, out_ids, out_lp, @as(i64, @intCast(rows)), @as(i64, @intCast(vocab)) }) |v| args.add(v);
        try cuda.launch.launch(o.m.llada3_shortlist, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, o.s, &args);
    }

    /// Multi-rank TP gather reduce: out[i] = bf16(sum_{r=0..world-1} bf(xg[r * n + i])).
    pub fn reduce(o: Ops, xg: u64, out: u64, n: usize, world: usize) !void {
        if (n == 0) return;
        if (world == 0 or world > 8 or xg == 0 or out == 0) return error.BadWorld;
        var a: cuda.Args = .{};
        inline for (.{ xg, out, @as(i64, @intCast(n)), @as(c_int, @intCast(world)) }) |v| a.add(v);
        try cuda.launch.launch(o.m.reduce, .{ .grid = .{ .x = cdiv(n, 256) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// Fused multi-rank TP reduce + residual add: x[i] = bf16(bf(x[i]) + bf16(sum_r xg[r * n + i])).
    pub fn reduceAdd(o: Ops, xg: u64, x: u64, n: usize, world: usize) !void {
        if (n == 0) return;
        if (world == 0 or world > 8 or xg == 0 or x == 0) return error.BadWorld;
        var a: cuda.Args = .{};
        inline for (.{ xg, x, @as(i64, @intCast(n)), @as(c_int, @intCast(world)) }) |v| a.add(v);
        try cuda.launch.launch(o.m.reduce_add, .{ .grid = .{ .x = cdiv(n, 256) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// Remap global expert picks into local EP [0, local_e) or skip sentinel local_e.
    pub fn epFilter(o: Ops, pick: u64, out: u64, n: usize, e_lo: usize, local_e: usize) !void {
        if (n == 0) return;
        if (local_e == 0 or pick == 0 or out == 0) return error.TpShape;
        var a: cuda.Args = .{};
        inline for (.{ pick, out, @as(c_int, @intCast(n)), @as(c_int, @intCast(e_lo)), @as(c_int, @intCast(local_e)) }) |v| a.add(v);
        try cuda.launch.launch(o.m.ep_filter, .{ .grid = .{ .x = cdiv(n, 256) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// The head-wise gate: v [rows][heads][dv] times bf16 sigmoid of g [rows][g_stride] column h (cuda.mla).
    pub fn gate(o: Ops, v: u64, g: u64, g_stride: usize, rows: usize, heads: usize, dv: usize) !void {
        try o.m.ling.mla.gate(o.s, v, g, g_stride, rows, heads, dv);
    }

    /// The device i32 at `pos` plus `r` into `out`.
    pub fn addI32(o: Ops, pos: u64, r: usize, out: u64) !void {
        try o.addI32Signed(pos, @intCast(r), out);
    }

    /// The device i32 at `pos` plus signed `r` into `out`.
    pub fn addI32Signed(o: Ops, pos: u64, r: i32, out: u64) !void {
        var a: cuda.Args = .{};
        inline for (.{ pos, @as(c_int, @intCast(r)), out }) |v| a.add(v);
        try cuda.launch.launch(o.m.add_i32, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, o.s, &a);
    }

    /// Ling 3D M-RoPE on 64 rotary dims (GPT-J pairs): pos3[p*3+axis] for p < frame_end, else p + delta.
    pub fn mrope(o: Ops, v: ops.RopeRows, rows: usize, heads: usize, pos: u64, pos3: u64, frame_end: usize, delta: i32, hw_n: u32, inv_freq: u64) !void {
        if (rows == 0 or heads == 0) return;
        var a: cuda.Args = .{};
        a.add(v.x);
        a.add(@as(i64, @intCast(v.x_row)));
        a.add(@as(i64, @intCast(v.x_head)));
        a.add(v.out);
        a.add(@as(i64, @intCast(v.o_row)));
        a.add(@as(i64, @intCast(v.o_head)));
        a.add(pos);
        a.add(pos3);
        a.add(@as(c_int, @intCast(frame_end)));
        a.add(@as(c_int, @intCast(delta)));
        a.add(@as(c_int, @intCast(hw_n)));
        a.add(inv_freq);
        try cuda.launch.launch(o.m.mrope, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = 32 } }, o.s, &a);
    }

    /// Splice bf16 vision feature rows into embedded prompt rows x [rows][hidden] where map[r] >= 0.
    pub fn spliceRows(o: Ops, vis_rows: u64, x: u64, map: u64, rows: usize, hidden: usize) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        inline for (.{ vis_rows, x, map }) |v| a.add(v);
        inline for (.{ rows, hidden }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(o.m.splice_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// Update CSA 8-block raw ring and finalize completed 4-token blocks into k_cache.
    pub fn csaUpdateKeys(o: Ops, wk_out: u64, wkg_out: u64, ape: u64, kn_w: u64, kn_b: u64, inv_freq: u64, pos_dev: u64, raw_k: u64, raw_g: u64, k_cache: u64, rows: usize, max_blocks: usize, ratio: u32, rope_base: u32, layernorm: bool, weighted: bool, eps: f32, pos3: u64, frame_end: usize, mrope_delta: i32, hw_n: u32) !void {
        if (rows == 0) return;
        if (ratio != 4 or max_blocks == 0) return error.LatentShape;
        var a: cuda.Args = .{};
        inline for (.{ wk_out, wkg_out, ape, kn_w, kn_b, inv_freq, pos_dev, raw_k, raw_g, k_cache }) |v| a.add(v);
        inline for (.{ rows, max_blocks, @as(usize, ratio), @as(usize, rope_base), @as(usize, @intFromBool(layernorm)), @as(usize, @intFromBool(weighted)) }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(eps);
        a.add(pos3);
        a.add(@as(c_int, @intCast(frame_end)));
        a.add(@as(c_int, @intCast(mrope_delta)));
        a.add(@as(c_int, @intCast(hw_n)));
        try cuda.launch.launch(o.m.csa_update_keys, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, o.s, &a);
    }

    /// Score complete compressed blocks [0..scored_blocks) per query row into `scores[rows][score_ld]`.
    pub fn csaScore(o: Ops, q_idx: u64, w_idx: u64, k_cache: u64, pos_dev: u64, scores: u64, rows: usize, scored_blocks: usize, idx_heads: u32, ratio: u32, budget: u32, score_ld: usize, max_blocks: usize) !void {
        if (rows == 0 or scored_blocks == 0) return;
        if (idx_heads == 0 or idx_heads > 64 or ratio != 4 or budget == 0 or budget > 512 or scored_blocks > score_ld) return error.LatentShape;
        var a: cuda.Args = .{};
        inline for (.{ q_idx, w_idx, k_cache, pos_dev, scores }) |v| a.add(v);
        inline for (.{ rows, @as(usize, idx_heads), @as(usize, ratio), @as(usize, budget), score_ld, max_blocks }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(o.m.csa_score, .{ .grid = .{ .x = cdiv(scored_blocks, 4), .y = @intCast(rows) }, .block = .{ .x = 128 } }, o.s, &a);
    }

    /// Exact radix top-K block selection + expansion into token lists [rows][tok_w] and counts [rows].
    pub fn csaTopkExpand(o: Ops, scores: u64, pos_dev: u64, tokens: u64, counts: u64, rows: usize, ratio: u32, budget: u32, score_ld: usize, tok_w: usize, max_blocks: usize) !void {
        if (rows == 0) return;
        if (ratio != 4 or budget == 0 or budget > 512 or tok_w < @as(usize, budget) * ratio + ratio - 1) return error.LatentShape;
        var a: cuda.Args = .{};
        inline for (.{ scores, pos_dev, tokens, counts }) |v| a.add(v);
        inline for (.{ rows, @as(usize, ratio), @as(usize, budget), score_ld, tok_w, max_blocks }) |v| a.add(@as(c_int, @intCast(v)));
        try cuda.launch.launch(o.m.csa_topk_expand, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, o.s, &a);
    }
};

/// MLA layer kv_b for absorbed path (bf16): keys wk [heads][nope][lw] and values wv [heads][v][lw].
pub const Absorb = struct { wk: u64, wv: u64 };

/// What the graph derives from the loaded weights: absorbed kv_b, each layer's slot, the rope table, a zero bias.
pub const Graph = struct {
    w: *const weights.Weights,
    store: weights.Store,
    slot: []u32, // loaded layer j's index among the loaded KDA layers, or among the MLA layers
    absorb: []Absorb, // by MLA slot
    kda_layers: usize,
    mla_layers: usize,
    freq: u64, // fp32 [32]: the rope's inv_freq
    zero_bias: u64, // fp32 [experts]: select's bias without moe_router_enable_expert_bias
    tp: ?*const cuda.tp_group.Group = null, // TP=2: the ranks' group, set by the engine (each block's one reduce)

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *const Modules, s: cuda.Stream, w: *const weights.Weights) !Graph {
        const c = &w.config;
        var g: Graph = .{ .w = w, .store = .{ .gpa = gpa, .d = d }, .slot = try gpa.alloc(u32, w.layers.len), .absorb = &.{}, .kda_layers = 0, .mla_layers = 0, .freq = 0, .zero_bias = 0 };
        errdefer g.drop(weights.drains(s)); // a failed drain leaks the store: a queued decode may still use it
        for (w.layers, g.slot) |l, *x| switch (l.mixer) {
            .kda => {
                x.* = @intCast(g.kda_layers);
                g.kda_layers += 1;
            },
            .mla => {
                x.* = @intCast(g.mla_layers);
                g.mla_layers += 1;
            },
        };
        if (c.rope_dim != ops.rope_width or c.rope_style != .gptj) return error.RopeNotBuilt;
        const f = ops.ropeFreqs(c.rope_theta);
        g.freq = try g.store.keep(std.mem.sliceAsBytes(&f), "ling.rope.inv_freq");
        const zero = try gpa.alloc(u8, @as(usize, c.experts) * 4);
        defer gpa.free(zero);
        @memset(zero, 0);
        g.zero_bias = try g.store.keep(zero, "ling.zero_bias");
        g.absorb = try gpa.alloc(Absorb, g.mla_layers);
        for (w.layers, g.slot) |l, x| if (l.mixer == .mla) {
            const mla_w = l.mixer.mla;
            g.absorb[x] = if (mla_w.wk != 0 and mla_w.wv != 0)
                .{ .wk = mla_w.wk, .wv = mla_w.wv }
            else
                try absorbOf(gpa, &g.store, m, s, c, mla_w.kv_b orelse return error.UnexpectedTensor, l.index);
        };
        return g;
    }

    pub fn deinit(g: *Graph) void {
        g.drop(true);
    }

    /// deinit, but the store's device buffers leaked unless `settled` (nothing queued can still use them).
    pub fn drop(g: *Graph, settled: bool) void {
        const gpa = g.store.gpa;
        gpa.free(g.slot);
        gpa.free(g.absorb);
        g.store.drop(settled);
        g.* = undefined;
    }
};

/// Free `b` after draining `s` if `pending`; a failed drain leaks it while the device may still read it.
fn freeDrained(s: cuda.Stream, b: *cuda.DeviceBuffer, pending: bool) void {
    if (!pending or weights.drains(s)) b.free();
}

/// kv_b in its loaded format through the lane on identity rows: W^T [lw][heads (nope + v)], regrouped by head.
fn absorbOf(gpa: std.mem.Allocator, store: *weights.Store, m: *const Modules, s: cuda.Stream, c: *const Config, kv_b: Proj, index: u32) !Absorb {
    const lw: usize = c.kv_lora;
    const h: usize = c.mla_heads;
    const nope: usize = c.nope;
    const dv: usize = c.v_dim;
    const per = nope + dv;
    const n = h * per;
    if (kv_b.outputs() != n or kv_b.inputs() != lw) return error.UnexpectedTensor;
    const eye = try gpa.alloc(u16, lw * lw);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..lw) |i| eye[i * lw + i] = 0x3f80; // bf16 1.0
    var pending = false; // the decode queued and not yet drained
    var x = try weights.uploaded(store.d, std.mem.sliceAsBytes(eye));
    defer freeDrained(s, &x, pending);
    var y = try cuda.DeviceBuffer.alloc(store.d, lw * n * 2);
    defer freeDrained(s, &y, pending);
    var part = try cuda.DeviceBuffer.alloc(store.d, @max(16, m.lane.partBytes(lw, switch (kv_b) {
        .fp8g, .nvfp4, .fp8, .bf16 => |q| q,
        else => return error.FormatNotBuilt,
    })));
    defer freeDrained(s, &part, pending);
    pending = true;
    try m.linear().decode(s, kv_b, .{ .x = x.ptr, .ldx = lw, .part = part.ptr }, y.ptr, lw);
    try s.synchronize();
    pending = false;
    const t = try gpa.alloc(u16, lw * n);
    defer gpa.free(t);
    try y.download(0, std.mem.sliceAsBytes(t));
    const wk = try gpa.alloc(u16, h * nope * lw);
    defer gpa.free(wk);
    const wv = try gpa.alloc(u16, h * dv * lw);
    defer gpa.free(wv);
    for (0..h) |hd| for (0..per) |j| for (0..lw) |col| {
        const v = t[col * n + hd * per + j];
        if (j < nope) wk[(hd * nope + j) * lw + col] = v else wv[(hd * dv + j - nope) * lw + col] = v;
    };
    var b: [64]u8 = undefined;
    return .{
        .wk = try store.keep(std.mem.sliceAsBytes(wk), try std.fmt.bufPrint(&b, "ling.{d}.absorb.wk", .{index})),
        .wv = try store.keep(std.mem.sliceAsBytes(wv), try std.fmt.bufPrint(&b, "ling.{d}.absorb.wv", .{index})),
    };
}
