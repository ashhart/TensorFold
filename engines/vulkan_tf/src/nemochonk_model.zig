//! NemoChonk (Mistral 5 Nano 95B-A7B MXFP4) native Vulkan 1.2-1.4 runtime engine.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const nc_cfg = @import("nemochonk_config.zig");
const weights = @import("nemochonk_weights.zig");
const nc_state = @import("nemochonk_state.zig");
const nc_layers = @import("nemochonk_layers.zig");
const nc_conc = @import("nemochonk_layers_concurrent.zig");
const nc_fwd = @import("nemochonk_forward.zig");
const nc_ver = @import("nemochonk_verify.zig");
const nc_common = @import("nemochonk_kernels_common.zig");
const nc_df2 = @import("nemochonk_dflash2.zig");
const samp = @import("sampler.zig");
const model_mod = @import("model.zig");

const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Encoder = gpu.Encoder;

pub const Pipelines = nc_state.Pipelines;
pub const GdpState = nc_state.GdpState;
pub const DsaState = nc_state.DsaState;
pub const State = nc_state.State;
pub const PrefixSnapshot = nc_state.PrefixSnapshot;
pub const Scratch = nc_state.Scratch;
pub const MAX_CHUNK_ROWS = nc_state.MAX_CHUNK_ROWS;
pub const LOG_ROWS = nc_state.LOG_ROWS;

pub fn isNemochonkDir(a: std.mem.Allocator, dir: []const u8) bool {
    const p = std.fs.path.join(a, &.{ dir, "params.json" }) catch return false;
    defer a.free(p);
    const bytes = os.readFileAlloc(a, p) catch return false;
    defer a.free(bytes);
    return std.mem.indexOf(u8, bytes, "\"hybrid_layer_pattern\"") != null and
        std.mem.indexOf(u8, bytes, "\"gdp\"") != null;
}

pub const NemochonkModel = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    pipes: Pipelines,
    w: weights.ModelWeights,
    st: State,
    sc: Scratch,
    use_mtp: bool,
    use_tree_mtp: bool = true,
    draft_depth: u32,
    tree_beam: u32 = 3,
    tree_max_depth: u32 = 4,
    tree_stop_thresh: f32 = 0.12,
    use_copy_draft: bool = true,
    dflash2: ?*nc_df2.DFlash2Drafter = null,
    use_dflash2: bool = true,
    load_ms: f64 = 0.0,
    /// Host logits scratch for stochastic sampling (T > 0) or golden parity
    host_logits: []f32,
    /// Prompt prefix snapshots (up to 4 cached prefixes)
    snaps: [4]?PrefixSnapshot = @splat(null),
    next_snap: usize = 0,
    /// Last live prompt+generated token history (for incremental reuse & copy drafter)
    live_tokens: std.ArrayListUnmanaged(u32) = .empty,
    last_argmax: u32 = 0,

    pub fn init(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        model_dir: []const u8,
        max_ctx: u32,
        opts: weights.LoadOptions,
        use_mtp: bool,
        draft_depth: u32,
    ) !NemochonkModel {
        const t0 = os.nowNs();
        const effective_load_mtp = opts.load_mtp and use_mtp;
        {
            const cfg_path = try std.fs.path.join(a, &.{ model_dir, "params.json" });
            defer a.free(cfg_path);
            const cfg_map = try os.mapFile(a, cfg_path);
            defer os.unmapFile(cfg_map);
            const pre_cfg = try nc_cfg.parse(a, cfg_map);
            _ = try pre_cfg.checkVramBudget(max_ctx, effective_load_mtp, ctx.caps);
        }
        var pipes = try Pipelines.init(a, ctx);
        errdefer pipes.deinit(ctx);

        var load_opts = opts;
        load_opts.load_mtp = effective_load_mtp;
        var w = try weights.ModelWeights.load(a, ctx, model_dir, load_opts);
        errdefer w.deinit();

        const mtp_on = use_mtp and w.mtp != null;
        var st = try State.init(a, ctx, w.c, max_ctx, mtp_on);
        errdefer st.deinit();

        var sc = try Scratch.init(ctx, &w.c, w.c.prefillChunkRows(), max_ctx);
        errdefer sc.deinit();

        const host_logits = try a.alloc(f32, w.c.vocab);
        errdefer a.free(host_logits);

        const load_ms = @as(f64, @floatFromInt(os.nowNs() - t0)) / 1e6;
        return .{
            .a = a,
            .ctx = ctx,
            .pipes = pipes,
            .w = w,
            .st = st,
            .sc = sc,
            .use_mtp = mtp_on,
            .draft_depth = std.math.clamp(draft_depth, 1, 4),
            .load_ms = load_ms,
            .host_logits = host_logits,
        };
    }

    pub fn loadDFlash2(self: *NemochonkModel, dir: []const u8) !void {
        if (self.dflash2) |old| old.deinit();
        self.dflash2 = try nc_df2.DFlash2Drafter.init(self.a, self, dir);
    }

    pub fn deinit(self: *NemochonkModel) void {
        if (self.dflash2) |df| df.deinit();
        for (&self.snaps) |*s| if (s.*) |*sn| sn.deinit(self.a);
        self.live_tokens.deinit(self.a);
        self.a.free(self.host_logits);
        self.sc.deinit();
        self.st.deinit();
        self.w.deinit();
        self.pipes.deinit(self.ctx);
    }

    pub fn totalVramBytes(self: *const NemochonkModel) u64 {
        const dfb: u64 = if (self.dflash2) |df| df.total_vram_bytes else 0;
        return self.w.total_vram_bytes + self.st.total_bytes + self.sc.total_bytes + dfb;
    }

    // Kernel dispatch helpers

    pub const ForwardOpts = struct {
        logits_rows: u32 = 1,
        start_block: u32 = 0,
        stop_after_block: ?u32 = null,
        skip_embed: bool = false,
        continue_next: bool = false,
        argmax_only: bool = false,
        capture_taps: bool = false,
        tree: nc_layers.TreeCfg = .{},
    };

    /// Encode full 40-block target forward pass into `enc` (reads `sc.ids[0..rows]`).
    pub fn encodeTarget(
        self: *const NemochonkModel,
        enc: *Encoder,
        rows: u32,
        pos_start: u32,
        commit: bool,
        kept: u32,
        opts: ForwardOpts,
    ) void {
        const c = &self.w.c;
        const H = c.hidden;

        if (!opts.skip_embed) {
            // 1. Embed into 3 wide residual streams
            enc.setPipeline(self.pipes.embed_wide);
            enc.setBuffer(self.sc.ids, 0, 0);
            enc.setBuffer(self.w.head.tok_emb, 0, 1);
            enc.setBuffer(self.sc.streams, 0, 2);
            enc.setU32Pair(H, rows, 3);
            enc.dispatchGroups(nc_common.ceilDiv(H / 8, 256), rows, 1);
            enc.barrier();

            // 2. Initial read for start_block
            const b0 = &self.w.blocks[opts.start_block];
            const b0_has_sc = b0.ffn == .moe and b0.ffn.moe.shortcut_read_logit != null and b0.ffn.moe.shortcut_norm != null;
            const b0_srd: ?[3]f32 = if (b0_has_sc) b0.ffn.moe.shortcut_rd else null;
            const b0_snw: ?BufferRef = if (b0_has_sc) b0.ffn.moe.shortcut_norm else null;
            nc_layers.encodeWideReadNorm(
                self,
                enc,
                b0.attn_conn.rd,
                b0.attn_norm,
                self.sc.x_mixer.view(0),
                b0_srd,
                b0_snw,
                if (b0_has_sc) self.sc.x_shortcut.view(0) else null,
                rows,
            );
        }

        const last_block: usize = if (opts.stop_after_block) |sb| @min(@as(usize, sb), self.w.blocks.len - 1) else self.w.blocks.len - 1;

        for (opts.start_block..last_block + 1) |bi| {
            const blk = &self.w.blocks[bi];
            var last_upd = self.sc.m_out.view(0);
            var last_extra: ?BufferRef = null;
            var last_conn = blk.attn_conn;

            if (blk.ffn == .moe) {
                const fc = blk.ffn_conn.?;
                const fn_w = blk.ffn_norm.?;
                if (blk.ffn.moe.shortcut_norm != null) {
                    const mid = nc_layers.MidNorm{ .wide = .{ .attn_conn = blk.attn_conn, .ffn_read_sc = fc.rd, .ffn_norm = fn_w } };
                    switch (blk.mixer) {
                        .gdp => |*g| nc_conc.encodeGdpMoeConcurrent(self, enc, blk.spec.gdp_idx, g, mid, &blk.ffn.moe, rows, commit, kept, opts.tree),
                        .dsa => |*d| nc_conc.encodeDsaMoeConcurrent(self, enc, d, self.st.dsa[blk.spec.dsa_idx], mid, &blk.ffn.moe, rows, pos_start, blk.spec.use_sparse, opts.tree),
                    }
                } else {
                    switch (blk.mixer) {
                        .gdp => |*g| nc_layers.encodeGdp(self, enc, blk.spec.gdp_idx, g, rows, commit, kept, opts.tree),
                        .dsa => |*d| nc_layers.encodeDsa(self, enc, d, self.st.dsa[blk.spec.dsa_idx], rows, pos_start, blk.spec.use_sparse, opts.tree),
                    }
                    nc_layers.encodeWideWriteRead(self, enc, self.sc.m_out.view(0), null, blk.attn_conn, fc.rd, fn_w, self.sc.x_ffn.view(0), null, null, null, rows);
                    nc_layers.encodeMoeFrom(self, enc, &blk.ffn.moe, self.sc.x_ffn.view(0), rows);
                }
                last_upd = self.sc.f_out.view(0);
                last_extra = if (blk.ffn.moe.shared_w2 != null) self.sc.s_out.view(0) else null;
                last_conn = fc;
            } else {
                switch (blk.mixer) {
                    .gdp => |*g| nc_layers.encodeGdp(self, enc, blk.spec.gdp_idx, g, rows, commit, kept, opts.tree),
                    .dsa => |*d| nc_layers.encodeDsa(self, enc, d, self.st.dsa[blk.spec.dsa_idx], rows, pos_start, blk.spec.use_sparse, opts.tree),
                }
                if (blk.ffn == .dense) {
                    const fc = blk.ffn_conn.?;
                    const fn_w = blk.ffn_norm.?;
                    nc_layers.encodeWideWriteRead(self, enc, self.sc.m_out.view(0), null, blk.attn_conn, fc.rd, fn_w, self.sc.x_ffn.view(0), null, null, null, rows);
                    nc_layers.encodeDenseFfn(self, enc, &blk.ffn.dense, rows);
                    last_upd = self.sc.f_out.view(0);
                    last_extra = null;
                    last_conn = fc;
                }
            }

            if (bi < last_block or (opts.continue_next and bi + 1 < self.w.blocks.len)) {
                const nxt = &self.w.blocks[bi + 1];
                const nxt_has_sc = nxt.ffn == .moe and nxt.ffn.moe.shortcut_read_logit != null and nxt.ffn.moe.shortcut_norm != null;
                const nxt_srd: ?[3]f32 = if (nxt_has_sc) nxt.ffn.moe.shortcut_rd else null;
                const nxt_snw: ?BufferRef = if (nxt_has_sc) nxt.ffn.moe.shortcut_norm else null;
                nc_layers.encodeWideWriteRead(
                    self,
                    enc,
                    last_upd,
                    last_extra,
                    last_conn,
                    nxt.attn_conn.rd,
                    nxt.attn_norm,
                    self.sc.x_mixer.view(0),
                    nxt_srd,
                    nxt_snw,
                    if (nxt_has_sc) self.sc.x_shortcut.view(0) else null,
                    rows,
                );
                if (opts.capture_taps) if (self.dflash2) |df| df.encodeTap(enc, self.sc.x_mixer.view(0), rows, bi);
                if (bi == last_block) return;
            } else if (opts.stop_after_block != null) {
                nc_layers.encodeWideWrite(self, enc, last_upd, last_extra, last_conn, rows);
                return;
            } else {
                nc_layers.encodeWideWriteRead(
                    self,
                    enc,
                    last_upd,
                    last_extra,
                    last_conn,
                    self.w.head.read_sc,
                    self.w.head.norm,
                    self.sc.h_final.view(0),
                    null,
                    null,
                    null,
                    rows,
                );
                if (opts.capture_taps) if (self.dflash2) |df| df.encodeTap(enc, self.sc.h_final.view(0), rows, bi);
            }
        }

        const lr = @min(opts.logits_rows, @min(rows, self.sc.logits_rows_max));
        if (lr > 0) {
            const row0 = rows - lr;
            const h_ref = self.sc.h_final.view(@as(usize, row0) * H * 2);
            if (opts.argmax_only and lr >= 1 and lr <= 16) {
                nc_layers.encodeLmHeadArgmax(self, enc, h_ref, self.w.head.lm_head, self.sc.tokens.view(0), lr, null);
            } else {
                nc_layers.encodeDense(self, enc, h_ref, self.w.head.lm_head, self.sc.logits.view(0), true, lr, H, c.vocab, 0.0);
                enc.barrier();
                nc_layers.encodeArgmax(self, enc, self.sc.tokens.view(0), lr);
            }
        }
    }

    /// Encode 1-layer MTP forward pass.
    pub fn encodeMtpEx(
        self: *const NemochonkModel,
        enc: *Encoder,
        ids_ref: BufferRef,
        h_in_ref: BufferRef,
        out_h_ref: BufferRef,
        out_tok_ref: ?BufferRef,
        rows: u32,
        pos_start: u32,
        use_draft_head: bool,
        tree: nc_layers.TreeCfg,
    ) void {
        const c = &self.w.c;
        const H = c.hidden;
        const mtp = &self.w.mtp.?;

        // 1. Fused embed + norm_e + norm_h + concat -> mtp_linear -> mtp_res
        enc.setPipeline(self.pipes.mtp_prep);
        enc.setRef(ids_ref, 0);
        enc.setBuffer(self.w.head.tok_emb, 0, 1);
        enc.setRef(h_in_ref, 2);
        enc.setRef(mtp.norm_e, 3);
        enc.setRef(mtp.norm_h, 4);
        enc.setBuffer(self.sc.mtp_cat, 0, 5);
        enc.setU32Pair(H, rows, 6);
        enc.setF32U32(c.norm_eps, 0, 7);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        nc_layers.encodeDense(self, enc, self.sc.mtp_cat.view(0), mtp.linear, self.sc.mtp_res.view(0), false, rows, 2 * H, H, 0.0);
        enc.barrier();

        // 2-5. MTP pre-norm + DSA + AddRmsNorm + MoE (concurrent shortcut for Nano, sequential for Flash-422B).
        if (mtp.moe.shortcut_norm) |sn| {
            enc.setPipeline(self.pipes.dual_rms_norm);
            enc.setBuffer(self.sc.mtp_res, 0, 0);
            enc.setRef(mtp.attn_norm, 1);
            enc.setBuffer(self.sc.x_mixer, 0, 2);
            enc.setRef(sn, 3);
            enc.setBuffer(self.sc.x_shortcut, 0, 4);
            enc.setU32Pair(H, rows, 5);
            enc.setF32U32(c.norm_eps, 1, 6);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();

            nc_conc.encodeDsaMoeConcurrent(self, enc, &mtp.dsa, self.st.mtp_dsa.?, .{ .mtp_add = mtp.ffn_norm }, &mtp.moe, rows, pos_start, true, tree);
        } else {
            enc.setPipeline(self.pipes.dual_rms_norm);
            enc.setBuffer(self.sc.mtp_res, 0, 0);
            enc.setRef(mtp.attn_norm, 1);
            enc.setBuffer(self.sc.x_mixer, 0, 2);
            enc.setRef(mtp.attn_norm, 3);
            enc.setBuffer(self.sc.x_mixer, 0, 4);
            enc.setU32Pair(H, rows, 5);
            enc.setF32U32(c.norm_eps, 0, 6);
            enc.dispatchGroups(rows, 1, 1);
            enc.barrier();

            nc_layers.encodeDsa(self, enc, &mtp.dsa, self.st.mtp_dsa.?, rows, pos_start, true, tree);
            nc_layers.dispatchMidNorm(self, enc, .{ .mtp_add = mtp.ffn_norm }, rows);
            enc.barrier();
            nc_layers.encodeMoeFrom(self, enc, &mtp.moe, self.sc.x_ffn.view(0), rows);
        }

        // 6. Residual add (f_out [+ s_out]) + mtp_norm -> out_h_ref
        enc.setPipeline(self.pipes.add_rms_norm);
        enc.setBuffer(self.sc.mtp_res, 0, 0);
        enc.setBuffer(self.sc.f_out, 0, 1);
        enc.setBuffer(self.sc.s_out, 0, 2);
        enc.setRef(mtp.final_norm, 3);
        enc.setRef(out_h_ref, 4);
        enc.setU32Pair(H, rows, 5);
        enc.setF32U32(c.norm_eps, @intFromBool(mtp.moe.shared_w2 != null), 6);
        enc.dispatchGroups(rows, 1, 1);
        enc.barrier();

        // 7. Optional last-row LM head + argmax directly into out_tok_ref!
        if (out_tok_ref) |tok_dst| {
            const last_h = out_h_ref.at(@as(usize, rows - 1) * H * 2);
            if (use_draft_head and self.w.head.draft_lm_head != null) {
                nc_layers.encodeLmHeadArgmax(self, enc, last_h, self.w.head.draft_lm_head.?, tok_dst, 1, self.w.head.draft_to_vocab);
            } else {
                nc_layers.encodeDense(self, enc, last_h, self.w.head.lm_head, self.sc.logits.view(0), true, 1, H, c.vocab, 0.0);
                enc.barrier();
                nc_layers.encodeArgmax(self, enc, tok_dst, 1);
            }
        }
    }

    /// Fused SINGLE-COMMAND-BUFFER K-token MTP draft (K = 3 or 4) + Target (K+1)-token verify!
    pub fn encodeFusedMtpVerify(
        self: *const NemochonkModel,
        enc: *Encoder,
        sync_rows: u32,
        depth: u32,
        mtp_pos: u32,
        target_pos: u32,
        kept: u32,
    ) void {
        const H: usize = self.w.c.hidden;
        var cur_h = self.sc.mtp_h_out.view(0);

        if (sync_rows > 0) {
            self.encodeMtpEx(
                enc,
                self.sc.mtp_sync_ids.view(0),
                self.sc.h_final.view(0),
                self.sc.mtp_h_out.view(0),
                self.sc.ids.view(4), // writes d1 into sc.ids[1]!
                sync_rows,
                mtp_pos,
                true,
                .{},
            );
            cur_h = self.sc.mtp_h_out.view(@as(usize, sync_rows - 1) * H * 2);
        }

        // Chained draft steps 2..depth (ping-pong between mtp_h_b and mtp_h_out)
        var ping = true;
        for (1..depth) |step_i| {
            const out_h = if (ping) self.sc.mtp_h_b.view(0) else self.sc.mtp_h_out.view(0);
            ping = !ping;
            const d_pos = mtp_pos + sync_rows + @as(u32, @intCast(step_i - 1));
            self.encodeMtpEx(
                enc,
                self.sc.ids.view(step_i * 4),
                cur_h,
                out_h,
                self.sc.ids.view((step_i + 1) * 4),
                1,
                d_pos,
                true,
                .{},
            );
            cur_h = out_h;
        }

        // Target verify (depth + 1) tokens in speculative mode (`commit = false`)
        self.encodeTarget(enc, depth + 1, target_pos, false, kept, .{ .logits_rows = depth + 1, .argmax_only = true });
    }

    pub const GenStats = nc_fwd.GenStats;

    pub fn generate(
        self: *NemochonkModel,
        prompt_ids: []const u32,
        max_tokens: usize,
        sampling: samp.SamplingParams,
        enable_prefix_cache: bool,
        cb: model_mod.TokenCallback,
        user_data: ?*anyopaque,
    ) !GenStats {
        return nc_fwd.generate(self, prompt_ids, max_tokens, sampling, enable_prefix_cache, cb, user_data);
    }

    pub fn verifyGolden(self: *NemochonkModel, golden_path: []const u8) !void {
        return nc_ver.verifyGolden(self, golden_path);
    }

    pub fn runProfile(self: *NemochonkModel) !void {
        return nc_ver.runProfile(self);
    }
};
