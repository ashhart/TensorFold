//! Per-step Metal scratch buffers for GLM-5.4 prefill and decode rounds.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const ec = @import("expert_cache.zig");
const kn = @import("kernels.zig");

pub const max_topk_banks: usize = 32; // covers 1 common + all retained Cycle-0 indexer anchors

pub const TopkBank = struct {
    indices: mtl.Buffer, // [max_rows, i_topk] u32
    nkeys: mtl.Buffer, // [max_rows] u32
};

pub const Scratch = struct {
    gpa: std.mem.Allocator,
    max_rows: u32,
    max_ctx: u32,
    ids: mtl.Buffer,
    row_meta: mtl.Buffer,
    h: mtl.Buffer,
    residual: mtl.Buffer,
    x_norm: mtl.Buffer,
    cycle_input: mtl.Buffer,
    beta: mtl.Buffer,
    q_a: mtl.Buffer,
    q_a_norm: mtl.Buffer,
    q_b: mtl.Buffer,
    kv_a: mtl.Buffer,
    q_lat: mtl.Buffer,
    q_rope: mtl.Buffer,
    mla_partial: mtl.Buffer,
    o_lat: mtl.Buffer,
    o_v: mtl.Buffer,
    idx_wqb: mtl.Buffer,
    idx_q: mtl.Buffer,
    idx_wk: mtl.Buffer,
    idx_wts: mtl.Buffer,
    idx_scores: mtl.Buffer,
    topk_banks: []TopkBank,
    /// Map effective anchor slot -> index into topk_banks[].
    anchor_bank: [cfg.max_effective_layers]u8 = @splat(0),
    moe_logits: mtl.Buffer,
    moe_pick: mtl.Buffer,
    moe_wts: mtl.Buffer,
    moe_jobs: mtl.Buffer,
    moe_pairs: mtl.Buffer,
    moe_act: mtl.Buffer,
    moe_routed: mtl.Buffer,
    mlp_g: mtl.Buffer,
    mlp_u: mtl.Buffer,
    mlp_act: mtl.Buffer,
    mlp_shared: mtl.Buffer,
    logits: mtl.Buffer,
    grammar_bits: mtl.Buffer,
    tokens: mtl.Buffer,
    mtp_emb: mtl.Buffer,
    mtp_eh: mtl.Buffer,
    mtp_h: mtl.Buffer,
    mtp_res: mtl.Buffer,
    mtp_xn: mtl.Buffer,
    verify_h: mtl.Buffer,
    ep_remote: []u8,

    pub fn init(gpa: std.mem.Allocator, device: mtl.Device, c: *const cfg.Config, max_rows: u32, max_ctx: u32) !Scratch {
        const mr: usize = max_rows;
        const opt = mtl.ResourceOptions.shared;
        const qk_dim: usize = c.nope + c.rope;
        const max_inter: usize = @max(c.dense_inter, c.moe_inter * @max(c.shared_experts, 1));
        const words: usize = (c.vocab + 31) / 32;

        // Compute retained Cycle-0 anchors that Cycle 1 reuses + 1 common bank (slot 0).
        const anchors = try c.indexAnchors();
        var anchor_bank: [cfg.max_effective_layers]u8 = @splat(0);
        var bank_count: usize = 1; // bank 0 = common non-retained bank
        for (c.firstLoopEnd()..c.firstCodaSlot()) |slot| {
            const anc = anchors[slot];
            if (anchor_bank[anc] == 0) {
                if (bank_count >= max_topk_banks) return error.TooManyTopkBanks;
                anchor_bank[anc] = @intCast(bank_count);
                bank_count += 1;
            }
        }
        // Map every effective slot to its anchor's bank.
        for (0..c.effectiveLayers()) |slot| {
            anchor_bank[slot] = anchor_bank[anchors[slot]];
        }

        const banks = try gpa.alloc(TopkBank, bank_count);
        var nb: usize = 0;
        errdefer {
            for (banks[0..nb]) |b| {
                b.indices.deinit();
                b.nkeys.deinit();
            }
            gpa.free(banks);
        }
        for (0..bank_count) |i| {
            const idx_b = try device.buffer(@max(mr * c.i_topk * 4, 256), opt);
            errdefer idx_b.deinit();
            const nk_b = try device.buffer(@max(mr * 4, 256), opt);
            banks[i] = .{ .indices = idx_b, .nkeys = nk_b };
            nb = i + 1;
        }

        const score_stride: usize = @max(max_ctx, 256);
        const pstride: usize = c.kv_lora + 2;

        const ids = try device.buffer(@max(mr * 4, 256), opt);
        errdefer ids.deinit();
        const row_meta = try device.buffer(@max(mr * @sizeOf(kn.RowMeta), 256), opt);
        errdefer row_meta.deinit();
        const h = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer h.deinit();
        const residual = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer residual.deinit();
        const x_norm = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer x_norm.deinit();
        const cycle_input = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer cycle_input.deinit();
        const beta = try device.buffer(@max(mr * 4, 256), opt);
        errdefer beta.deinit();
        const q_a = try device.buffer(@max(mr * c.q_lora * 2, 256), opt);
        errdefer q_a.deinit();
        const q_a_norm = try device.buffer(@max(mr * c.q_lora * 2, 256), opt);
        errdefer q_a_norm.deinit();
        const q_b = try device.buffer(@max(mr * c.heads * qk_dim * 2, 256), opt);
        errdefer q_b.deinit();
        const kv_a = try device.buffer(@max(mr * (c.kv_lora + c.rope) * 2, 256), opt);
        errdefer kv_a.deinit();
        const q_lat = try device.buffer(@max(mr * c.heads * c.kv_lora * 4, 256), opt);
        errdefer q_lat.deinit();
        const q_rope = try device.buffer(@max(mr * c.heads * c.rope * 4, 256), opt);
        errdefer q_rope.deinit();
        const mla_partial = try device.buffer(@max(mr * c.heads * 17 * pstride * 4, 256), opt);
        errdefer mla_partial.deinit();
        const o_lat = try device.buffer(@max(mr * c.heads * c.kv_lora * 4, 256), opt);
        errdefer o_lat.deinit();
        const o_v = try device.buffer(@max(mr * c.heads * c.v_dim * 2, 256), opt);
        errdefer o_v.deinit();
        const idx_wqb = try device.buffer(@max(mr * c.i_heads * c.i_dim * 2, 256), opt);
        errdefer idx_wqb.deinit();
        const idx_q = try device.buffer(@max(mr * c.i_heads * c.i_dim * 2, 256), opt);
        errdefer idx_q.deinit();
        const idx_wk = try device.buffer(@max(mr * c.i_dim * 2, 256), opt);
        errdefer idx_wk.deinit();
        const idx_wts = try device.buffer(@max(mr * c.i_heads * 4, 256), opt);
        errdefer idx_wts.deinit();
        const idx_scores = try device.buffer(@max(mr * score_stride * 4, 256), opt);
        errdefer idx_scores.deinit();
        const moe_logits = try device.buffer(@max(mr * c.experts * 4, 256), opt);
        errdefer moe_logits.deinit();
        const moe_pick = try device.buffer(@max(mr * c.topk * 4, 256), opt);
        errdefer moe_pick.deinit();
        const moe_wts = try device.buffer(@max(mr * c.topk * 4, 256), opt);
        errdefer moe_wts.deinit();
        const moe_jobs = try device.buffer(@max(@as(usize, c.experts) * @sizeOf(ec.MoeJob), 256), opt);
        errdefer moe_jobs.deinit();
        const moe_pairs = try device.buffer(@max(mr * c.topk * 4, 256), opt);
        errdefer moe_pairs.deinit();
        const moe_act = try device.buffer(@max(mr * c.topk * c.moe_inter * 2, 256), opt);
        errdefer moe_act.deinit();
        const moe_routed = try device.buffer(@max(mr * c.topk * c.hidden * 2, 256), opt);
        errdefer moe_routed.deinit();
        const mlp_g = try device.buffer(@max(mr * max_inter * 2, 256), opt);
        errdefer mlp_g.deinit();
        const mlp_u = try device.buffer(@max(mr * max_inter * 2, 256), opt);
        errdefer mlp_u.deinit();
        const mlp_act = try device.buffer(@max(mr * max_inter * 2, 256), opt);
        errdefer mlp_act.deinit();
        const mlp_shared = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer mlp_shared.deinit();
        const logits = try device.buffer(@max(mr * c.vocab * 4, 256), opt);
        errdefer logits.deinit();
        const grammar_bits = try device.buffer(@max(mr * words * 4, 256), opt);
        errdefer grammar_bits.deinit();
        const tokens = try device.buffer(@max(mr * 4, 256), opt);
        errdefer tokens.deinit();
        const mtp_emb = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer mtp_emb.deinit();
        const mtp_eh = try device.buffer(@max(mr * c.hidden * 4, 256), opt);
        errdefer mtp_eh.deinit();
        const mtp_h = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer mtp_h.deinit();
        const mtp_res = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer mtp_res.deinit();
        const mtp_xn = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer mtp_xn.deinit();
        const verify_h = try device.buffer(@max(mr * c.hidden * 2, 256), opt);
        errdefer verify_h.deinit();
        const ep_chunk: usize = @min(mr, 64);
        const ep_remote = try gpa.alloc(u8, @max(ep_chunk * c.topk * c.hidden * 2, 256));
        errdefer gpa.free(ep_remote);

        return .{
            .gpa = gpa,
            .max_rows = max_rows,
            .max_ctx = max_ctx,
            .ids = ids,
            .row_meta = row_meta,
            .h = h,
            .residual = residual,
            .x_norm = x_norm,
            .cycle_input = cycle_input,
            .beta = beta,
            .q_a = q_a,
            .q_a_norm = q_a_norm,
            .q_b = q_b,
            .kv_a = kv_a,
            .q_lat = q_lat,
            .q_rope = q_rope,
            .mla_partial = mla_partial,
            .o_lat = o_lat,
            .o_v = o_v,
            .idx_wqb = idx_wqb,
            .idx_q = idx_q,
            .idx_wk = idx_wk,
            .idx_wts = idx_wts,
            .idx_scores = idx_scores,
            .topk_banks = banks,
            .anchor_bank = anchor_bank,
            .moe_logits = moe_logits,
            .moe_pick = moe_pick,
            .moe_wts = moe_wts,
            .moe_jobs = moe_jobs,
            .moe_pairs = moe_pairs,
            .moe_act = moe_act,
            .moe_routed = moe_routed,
            .mlp_g = mlp_g,
            .mlp_u = mlp_u,
            .mlp_act = mlp_act,
            .mlp_shared = mlp_shared,
            .logits = logits,
            .grammar_bits = grammar_bits,
            .tokens = tokens,
            .mtp_emb = mtp_emb,
            .mtp_eh = mtp_eh,
            .mtp_h = mtp_h,
            .mtp_res = mtp_res,
            .mtp_xn = mtp_xn,
            .verify_h = verify_h,
            .ep_remote = ep_remote,
        };
    }

    pub fn deinit(self: *Scratch) void {
        self.gpa.free(self.ep_remote);
        self.verify_h.deinit();
        self.mtp_xn.deinit();
        self.mtp_res.deinit();
        self.mtp_h.deinit();
        self.mtp_eh.deinit();
        self.mtp_emb.deinit();
        self.tokens.deinit();
        self.grammar_bits.deinit();
        self.logits.deinit();
        self.mlp_shared.deinit();
        self.mlp_act.deinit();
        self.mlp_u.deinit();
        self.mlp_g.deinit();
        self.moe_routed.deinit();
        self.moe_act.deinit();
        self.moe_pairs.deinit();
        self.moe_jobs.deinit();
        self.moe_wts.deinit();
        self.moe_pick.deinit();
        self.moe_logits.deinit();
        for (self.topk_banks) |b| {
            b.indices.deinit();
            b.nkeys.deinit();
        }
        self.gpa.free(self.topk_banks);
        self.idx_scores.deinit();
        self.idx_wts.deinit();
        self.idx_wk.deinit();
        self.idx_q.deinit();
        self.idx_wqb.deinit();
        self.o_v.deinit();
        self.o_lat.deinit();
        self.mla_partial.deinit();
        self.q_rope.deinit();
        self.q_lat.deinit();
        self.kv_a.deinit();
        self.q_b.deinit();
        self.q_a_norm.deinit();
        self.q_a.deinit();
        self.beta.deinit();
        self.cycle_input.deinit();
        self.x_norm.deinit();
        self.residual.deinit();
        self.h.deinit();
        self.row_meta.deinit();
        self.ids.deinit();
    }
};
