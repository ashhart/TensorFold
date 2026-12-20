//! Host-side metadata staging & GPU sampling encoder for NemoChonk verify/verifyTree.
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const kernels = @import("kernels.zig");
const ks = @import("kernels_sample.zig");
const Scratch = @import("round.zig").Scratch;

pub const Plan = ks.Plan;

pub fn prepareWindow(sc: *Scratch, w: be.Window, row_off: usize, vocab: u32) Plan {
    const rows = w.rows();
    const words: usize = (vocab + 31) / 32;
    const meta_all = sc.sample_meta.slice(ks.SampleRowMeta, sc.logits_rows_max);
    const mask_all = sc.sample_masks.slice(u32, @as(usize, sc.logits_rows_max) * words);
    var plan = Plan{};
    const sp_opt = w.stream.sampling;
    const is_sampled = (sp_opt != null and sp_opt.?.temperature > 0);
    const r_rule = if (is_sampled) sp_opt.?.gpuRule() else null;
    const row_need_full = if (r_rule) |rr| (rr.top_k != 0 and rr.top_k < vocab) or (rr.top_p > 0.0 and rr.top_p < 1.0) else false;
    for (0..rows) |r| {
        const dst_r = row_off + r;
        const has_mask = (w.masks.len >= (r + 1) * words);
        if (has_mask) {
            @memcpy(mask_all[dst_r * words ..][0..words], w.masks[r * words ..][0..words]);
            plan.any_mask = true;
        }
        if (r_rule) |rr| {
            plan.any_sampled = true;
            if (row_need_full) plan.need_full = true;
            meta_all[dst_r] = .{
                .seed = rr.seed,
                .pos = @intCast(w.positions[r]),
                .top_k = rr.top_k,
                .inv_t = rr.inv_t,
                .top_p = rr.top_p,
                .near = rr.near,
                .min_log = rr.min_log,
                .has_mask = @intFromBool(has_mask),
            };
        } else {
            meta_all[dst_r] = .{
                .inv_t = 0.0,
                .has_mask = @intFromBool(has_mask),
            };
        }
    }
    return plan;
}

pub fn encode(k: *const kernels.Kernels, sc: *const Scratch, enc: mtl.ComputeEncoder, rows: u32, vocab: u32, plan: Plan) void {
    k.sample.encode(
        enc,
        sc.ref("logits"),
        sc.ref("sample_masks"),
        sc.ref("sample_meta"),
        sc.ref("argmax_part"),
        sc.ref("sample_row_max"),
        sc.ref("sample_race_part"),
        sc.ref("tokens"),
        rows,
        vocab,
        plan,
    );
}
