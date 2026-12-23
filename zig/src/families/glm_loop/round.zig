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
    ep_wts: mtl.Buffer,
    ep_remote: mtl.Buffer,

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

        var s: Scratch = .{
            .gpa = gpa,
            .max_rows = max_rows,
            .max_ctx = max_ctx,
            .ids = try device.buffer(@max(mr * 4, 256), opt),
            .row_meta = try device.buffer(@max(mr * @sizeOf(kn.RowMeta), 256), opt),
            .h = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .residual = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .x_norm = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .cycle_input = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .beta = try device.buffer(@max(mr * 4, 256), opt),
            .q_a = try device.buffer(@max(mr * c.q_lora * 2, 256), opt),
            .q_a_norm = try device.buffer(@max(mr * c.q_lora * 2, 256), opt),
            .q_b = try device.buffer(@max(mr * c.heads * qk_dim * 2, 256), opt),
            .kv_a = try device.buffer(@max(mr * (c.kv_lora + c.rope) * 2, 256), opt),
            .q_lat = try device.buffer(@max(mr * c.heads * c.kv_lora * 4, 256), opt),
            .q_rope = try device.buffer(@max(mr * c.heads * c.rope * 4, 256), opt),
            .mla_partial = try device.buffer(@max(mr * c.heads * 17 * pstride * 4, 256), opt),
            .o_lat = try device.buffer(@max(mr * c.heads * c.kv_lora * 4, 256), opt),
            .o_v = try device.buffer(@max(mr * c.heads * c.v_dim * 2, 256), opt),
            .idx_wqb = try device.buffer(@max(mr * c.i_heads * c.i_dim * 2, 256), opt),
            .idx_q = try device.buffer(@max(mr * c.i_heads * c.i_dim * 2, 256), opt),
            .idx_wk = try device.buffer(@max(mr * c.i_dim * 2, 256), opt),
            .idx_wts = try device.buffer(@max(mr * c.i_heads * 4, 256), opt),
            .idx_scores = try device.buffer(@max(mr * score_stride * 4, 256), opt),
            .topk_banks = banks,
            .anchor_bank = anchor_bank,
            .moe_logits = try device.buffer(@max(mr * c.experts * 4, 256), opt),
            .moe_pick = try device.buffer(@max(mr * c.topk * 4, 256), opt),
            .moe_wts = try device.buffer(@max(mr * c.topk * 4, 256), opt),
            .moe_jobs = try device.buffer(@max(@as(usize, c.experts) * @sizeOf(ec.MoeJob), 256), opt),
            .moe_pairs = try device.buffer(@max(mr * c.topk * 4, 256), opt),
            .moe_act = try device.buffer(@max(mr * c.topk * c.moe_inter * 2, 256), opt),
            .moe_routed = try device.buffer(@max(mr * c.topk * c.hidden * 2, 256), opt),
            .mlp_g = try device.buffer(@max(mr * max_inter * 2, 256), opt),
            .mlp_u = try device.buffer(@max(mr * max_inter * 2, 256), opt),
            .mlp_act = try device.buffer(@max(mr * max_inter * 2, 256), opt),
            .mlp_shared = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .logits = try device.buffer(@max(mr * c.vocab * 4, 256), opt),
            .grammar_bits = try device.buffer(@max(mr * words * 4, 256), opt),
            .tokens = try device.buffer(@max(mr * 4, 256), opt),
            .mtp_emb = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .mtp_eh = try device.buffer(@max(mr * c.hidden * 4, 256), opt),
            .mtp_h = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .mtp_res = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .mtp_xn = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .verify_h = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
            .ep_wts = try device.buffer(@max(mr * c.topk * 4, 256), opt),
            .ep_remote = try device.buffer(@max(mr * c.hidden * 2, 256), opt),
        };
        _ = &s;
        return s;
    }

    pub fn deinit(self: *Scratch) void {
        self.ep_remote.deinit();
        self.ep_wts.deinit();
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
