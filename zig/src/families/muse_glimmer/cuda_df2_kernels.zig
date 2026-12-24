//! Muse-Glimmer-1.5-30B DFlash-2 speculative drafter CUDA kernel launch wrappers (Graph-safe).
const cuda = @import("cuda");
const kern = @import("cuda_kernels.zig");

pub const topk_chunks: u32 = 64;
pub const topk_k: u32 = 16;

pub const Df2Ops = struct {
    mod: cuda.Module,
    qk_norm_rope_kv: cuda.Function,
    conv_prep: cuda.Function,
    conv_finish_add: cuda.Function,
    attn: cuda.Function,
    softcap_topk_p1: cuda.Function,
    topk_p2: cuda.Function,
    walk: cuda.Function,
    prep_verify: cuda.Function,
    tree_walk: cuda.Function,
    taps_compact: cuda.Function,
    block_embed_bf16: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Df2Ops {
        if (!kern.available) return error.BuiltWithoutKernels;
        return loadImage(d, kern.images.dflash2);
    }

    pub fn loadImage(d: *const cuda.Driver, img: []const u8) !Df2Ops {
        var mod = try cuda.Module.load(d, img);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .qk_norm_rope_kv = try mod.function("tf_mg_df_qk_norm_rope_kv"),
            .conv_prep = try mod.function("tf_mg_df_conv_prep"),
            .conv_finish_add = try mod.function("tf_mg_df_conv_finish_add"),
            .attn = try mod.function("tf_mg_df_attn"),
            .softcap_topk_p1 = try mod.function("tf_mg_df_softcap_topk_p1"),
            .topk_p2 = try mod.function("tf_mg_df_topk_p2"),
            .walk = try mod.function("tf_mg_df_walk"),
            .prep_verify = try mod.function("tf_mg_df_prep_verify"),
            .tree_walk = try mod.function("tf_mg_df_tree_walk"),
            .taps_compact = try mod.function("tf_mg_df_taps_compact"),
            .block_embed_bf16 = try mod.function("tf_mg_df_block_embed_bf16"),
        };
    }

    pub fn unload(o: *Df2Ops) void {
        o.mod.unload();
        o.* = undefined;
    }

    pub fn launchQkNormRopeKv(
        o: *const Df2Ops,
        s: cuda.Stream,
        q: u64,
        k_in: u64,
        v_in: u64,
        qw: u64,
        kw: u64,
        k_cache: u64,
        v_cache: u64,
        pos_dev: u64,
        rows: u32,
        n_heads: u32,
        n_kv: u32,
        slot: u32,
        ring_size: u32,
        mode: u32,
        eps: f32,
        theta: f32,
    ) !void {
        if (rows == 0) return;
        const gx: u32 = if (mode == 0) n_kv else (n_heads + n_kv);
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k_in);
        a.add(v_in);
        a.add(qw);
        a.add(kw);
        a.add(k_cache);
        a.add(v_cache);
        a.add(pos_dev);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, @intCast(n_kv)));
        a.add(@as(i32, @intCast(slot)));
        a.add(@as(i32, @intCast(ring_size)));
        a.add(@as(i32, @intCast(mode)));
        a.add(eps);
        a.add(theta);
        try cuda.launch.launch(o.qk_norm_rope_kv, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 64 } }, s, &a);
    }

    pub fn launchConvPrep(
        o: *const Df2Ops,
        s: cuda.Stream,
        x: u64,
        dyn: u64,
        base: u64,
        y: u64,
        rows: u32,
        width: u32,
        block: u32,
        groups: u32,
        taps: u32,
    ) !void {
        if (rows == 0) return;
        const gx: u32 = (width + 255) >> 8;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(dyn);
        a.add(base);
        a.add(y);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(width)));
        a.add(@as(i32, @intCast(block)));
        a.add(@as(i32, @intCast(groups)));
        a.add(@as(i32, @intCast(taps)));
        try cuda.launch.launch(o.conv_prep, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn launchConvFinishAdd(
        o: *const Df2Ops,
        s: cuda.Stream,
        res: u64,
        upd: u64,
        dyn: u64,
        base: u64,
        rows: u32,
        width: u32,
        block: u32,
        groups: u32,
        taps: u32,
    ) !void {
        return o.launchConvFinishAddEx(s, res, upd, dyn, base, rows, width, block, groups, taps, 0, 1);
    }

    pub fn launchConvFinishAddEx(
        o: *const Df2Ops,
        s: cuda.Stream,
        res: u64,
        upd: u64,
        dyn: u64,
        base: u64,
        rows: u32,
        width: u32,
        block: u32,
        groups: u32,
        taps: u32,
        sk_part: u64,
        sk_splits: u32,
    ) !void {
        if (rows == 0) return;
        const gx: u32 = (width + 255) >> 8;
        var a: cuda.Args = .{};
        a.add(res);
        a.add(upd);
        a.add(dyn);
        a.add(base);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(width)));
        a.add(@as(i32, @intCast(block)));
        a.add(@as(i32, @intCast(groups)));
        a.add(@as(i32, @intCast(taps)));
        a.add(sk_part);
        a.add(@as(i32, @intCast(sk_splits)));
        try cuda.launch.launch(o.conv_finish_add, .{ .grid = .{ .x = gx, .y = rows }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn launchAttn(
        o: *const Df2Ops,
        s: cuda.Stream,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        out: u64,
        pos0_dev: u64,
        rows: u32,
        n_heads: u32,
        n_kv: u32,
        slot: u32,
        window: u32,
        ring_size: u32,
        sm_scale: f32,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k_cache);
        a.add(v_cache);
        a.add(out);
        a.add(pos0_dev);
        a.add(@as(i32, @intCast(rows)));
        a.add(@as(i32, @intCast(n_heads)));
        a.add(@as(i32, @intCast(n_kv)));
        a.add(@as(i32, @intCast(slot)));
        a.add(@as(i32, @intCast(window)));
        a.add(@as(i32, @intCast(ring_size)));
        a.add(sm_scale);
        try cuda.launch.launch(o.attn, .{ .grid = .{ .x = n_heads, .y = rows }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn launchTopk(
        o: *const Df2Ops,
        s: cuda.Stream,
        logits: u64,
        p1_v: u64,
        p1_i: u64,
        uv: u64,
        ui: u64,
        vocab: u32,
        rows: u32,
        out_mult: f32,
        softcap: f32,
    ) !void {
        if (rows == 0) return;
        var a1: cuda.Args = .{};
        a1.add(logits);
        a1.add(p1_v);
        a1.add(p1_i);
        a1.add(@as(i32, @intCast(vocab)));
        a1.add(@as(i32, @intCast(rows)));
        a1.add(@as(i32, @intCast(topk_chunks)));
        a1.add(out_mult);
        a1.add(softcap);
        try cuda.launch.launch(o.softcap_topk_p1, .{ .grid = .{ .x = topk_chunks, .y = rows }, .block = .{ .x = 256 } }, s, &a1);

        var a2: cuda.Args = .{};
        a2.add(p1_v);
        a2.add(p1_i);
        a2.add(uv);
        a2.add(ui);
        a2.add(@as(i32, @intCast(rows)));
        a2.add(@as(i32, @intCast(topk_chunks * topk_k)));
        a2.add(@as(i32, @intCast(topk_k)));
        try cuda.launch.launch(o.topk_p2, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, s, &a2);
    }

    pub fn launchWalk(
        o: *const Df2Ops,
        s: cuda.Stream,
        uv: u64,
        ui: u64,
        sg_h: u64,
        pred_cb: u64,
        succ_cb: u64,
        anchor_dev: u64,
        out_drafts: u64,
        slots: u32,
        rank: u32,
        top: u32,
        vocab: u32,
    ) !void {
        var a: cuda.Args = .{};
        a.add(uv);
        a.add(ui);
        a.add(sg_h);
        a.add(pred_cb);
        a.add(succ_cb);
        a.add(anchor_dev);
        a.add(out_drafts);
        a.add(@as(i32, @intCast(slots)));
        a.add(@as(i32, @intCast(rank)));
        a.add(@as(i32, @intCast(top)));
        a.add(@as(i32, @intCast(vocab)));
        try cuda.launch.launch(o.walk, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn launchPrepVerify(
        o: *const Df2Ops,
        s: cuda.Stream,
        anchor_dev: u64,
        drafts_dev: u64,
        pos0_dev: u64,
        verify_ids: u64,
        verify_pos: u64,
        block: u32,
    ) !void {
        var a: cuda.Args = .{};
        a.add(anchor_dev);
        a.add(drafts_dev);
        a.add(pos0_dev);
        a.add(verify_ids);
        a.add(verify_pos);
        a.add(@as(i32, @intCast(block)));
        try cuda.launch.launch(o.prep_verify, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, s, &a);
    }

    pub fn launchBlockEmbedBf16(
        o: *const Df2Ops,
        s: cuda.Stream,
        table: u64,
        anchor_dev: u64,
        out: u64,
        hidden: u32,
        vocab: u32,
        block: u32,
        mask_tok: u32,
    ) !void {
        const gx: u32 = (hidden + 255) >> 8;
        var a: cuda.Args = .{};
        a.add(table);
        a.add(anchor_dev);
        a.add(out);
        a.add(@as(i32, @intCast(hidden)));
        a.add(@as(i32, @intCast(vocab)));
        a.add(@as(i32, @intCast(block)));
        a.add(mask_tok);
        try cuda.launch.launch(o.block_embed_bf16, .{ .grid = .{ .x = gx, .y = block }, .block = .{ .x = 256 } }, s, &a);
    }
};
