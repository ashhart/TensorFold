//! model: verifyChain, verifyTree, commitKeep in their own module.
const owner_mod = @import("model.zig");
const GdnHistCommitParams = owner_mod.GdnHistCommitParams;
const GdnScanParams = owner_mod.GdnScanParams;
const KvCompactParams = owner_mod.KvCompactParams;
const Model = owner_mod.Model;
const nowMs = owner_mod.nowMs;
const std = owner_mod.std;
const verify_exec = @import("verify_tree_exec.zig");

pub const Methods = struct {
    pub fn verifyChain(self: *Model, tokens: []const u32) ![]const u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.verify_rows) return error.BatchTooLarge;
        const rows: u32 = @intCast(tokens.len);
        var parents: [128]i32 = undefined;
        for (0..rows) |r| parents[r] = @as(i32, @intCast(r)) - 1;
        return self.verifyTree(tokens, parents[0..rows], false);
    }

    pub fn verifyTree(self: *Model, tokens: []const u32, parents: []const i32, is_tree: bool) ![]const u32 {
        try @import("owner_lifecycle.zig").admitStaging(self);
        return verify_exec.verifyTree(self, tokens, parents, is_tree, nowMs());
    }

    pub fn commitKeep(self: *Model, accepted_rows: []const u32) !void {
        const keep_len: u32 = @intCast(accepted_rows.len);
        std.debug.assert(keep_len > 0 and keep_len <= self.verify_rows);
        try @import("owner_lifecycle.zig").admitStaging(self);

        var contiguous = true;
        const step_dst = self.scan_steps_buf.slice(u32, keep_len);
        const keep_dst = self.keep_rows_buf.slice(u32, keep_len);
        for (accepted_rows, 0..) |r, i| {
            step_dst[i] = r;
            keep_dst[i] = r;
            if (r != i) contiguous = false;
        }

        // Compute new 3-tap history sources from [hist0, hist1, hist2, keep_qkv[accepted_rows...]]
        const hist_src0: u32 = if (keep_len >= 3) 3 + accepted_rows[keep_len - 3] else if (keep_len == 2) 2 else 1;
        const hist_src1: u32 = if (keep_len >= 2) 3 + accepted_rows[keep_len - 2] else 2;
        const hist_src2: u32 = 3 + accepted_rows[keep_len - 1];

        const c = self.c;
        const n_lin = c.numLinearLayers();
        if (n_lin == 0 and contiguous) {
            self.pos += keep_len;
            return;
        }
        const gdn_qkv_dim: u32 = @intCast(c.gdnQkvDim());

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // Advance all GDN layers (state + conv history) in one pass
        for (0..n_lin) |lin_idx| {
            const state_ref = self.gdn_state_buf.view(lin_idx * self.gdn_state_stride);
            const hist_ref = self.gdn_hist_buf.view(lin_idx * self.gdn_hist_stride);
            const vbase = lin_idx * self.gdn_vl.layer_stride;

            enc.setPipeline(self.p.gdn_scan_1.?);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.q_off), 0);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.k_off), 1);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.v_off), 2);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.decay_off), 3);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.mix_off), 4);
            enc.setRef(state_ref, 5);
            enc.setBuffer(self.scan_steps_buf, 0, 6);
            enc.setValue(GdnScanParams{
                .rows = keep_len,
                .nk = @intCast(c.gdn_k_heads),
                .nv = @intCast(c.gdn_v_heads),
                .commit_state = 1,
            }, 7);
            enc.setBuffer(self.gdn_scan_out_buf, 0, 8);
            enc.dispatchGroups(.{ .width = 1, .height = c.gdn_v_dim / 4, .depth = c.gdn_v_heads }, .{ .width = 32, .height = 1, .depth = 1 });

            enc.setPipeline(self.p.gdn_commit_history.?);
            enc.setRef(self.gdn_verify_buf.view(vbase + self.gdn_vl.qkv_off), 0);
            enc.setRef(hist_ref, 1);
            enc.setValue(GdnHistCommitParams{
                .qkv_dim = gdn_qkv_dim,
                .in_proj_stride = gdn_qkv_dim,
                .src0 = hist_src0,
                .src1 = hist_src1,
                .src2 = hist_src2,
            }, 2);
            enc.dispatchThreads(.{ .width = gdn_qkv_dim / 4, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }

        // If tree accepted rows were non-contiguous, compact K/V cache slots into [pos .. pos + keep_len)
        if (!contiguous) {
            const n_full = c.numFullLayers();
            const row_u4: u32 = @intCast((c.num_kv_heads * c.head_dim * 2) / 16);
            const kp = KvCompactParams{
                .base_pos = self.pos,
                .keep_len = keep_len,
                .row_u4 = row_u4,
            };
            for (0..n_full) |full_idx| {
                const k_ref = self.k_cache_buf.view(full_idx * self.kv_layer_stride);
                const v_ref = self.v_cache_buf.view(full_idx * self.kv_layer_stride);

                enc.setPipeline(self.p.kv_compact_gather);
                enc.setRef(k_ref, 0);
                enc.setRef(v_ref, 1);
                enc.setBuffer(self.keep_rows_buf, 0, 2);
                enc.setBuffer(self.kv_tmp_k_buf, 0, 3);
                enc.setBuffer(self.kv_tmp_v_buf, 0, 4);
                enc.setValue(kp, 5);
                enc.dispatchThreads(.{ .width = row_u4, .height = keep_len, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p.kv_compact_scatter);
                enc.setBuffer(self.kv_tmp_k_buf, 0, 0);
                enc.setBuffer(self.kv_tmp_v_buf, 0, 1);
                enc.setRef(k_ref, 2);
                enc.setRef(v_ref, 3);
                enc.setValue(kp, 4);
                enc.dispatchThreads(.{ .width = row_u4, .height = keep_len, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();
        self.pos += keep_len;
    }
};
