//! Pre-elide hot-slot planning helper for MODE=pinned CUDA SiOQ-DynaMoE.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tp = @import("tp");
const env = @import("sys").environment;
const lru = core.sioq_dynamoe_lru;
const Config = @import("config.zig").Config;
const types = @import("sioq_dynamoe_cuda_types.zig");
const cfg = @import("sioq_dynamoe_cuda_cfg.zig");
const upload = @import("sioq_dynamoe_cuda_upload.zig");
const c_io = types.c_io;
const O_RDONLY = types.O_RDONLY;
const MIN_LAYER_FLOOR = types.MIN_LAYER_FLOOR;
const STAGING_SLOTS = types.STAGING_SLOTS;
const DescEntry = types.DescEntry;
const PreElidePlan = upload.PreElidePlan;

pub fn buildPreElidePlan(
    gpa: std.mem.Allocator,
    ctx: *const cuda.Context,
    dir: []const u8,
    c: *const Config,
    descs: [][3]DescEntry,
    ep_len: usize,
    parsed_hot_split: lru.HotSplit,
    plan_link: ?*tp.planlink.PlanLink,
) !PreElidePlan {
    var pre_elide: PreElidePlan = .{};
    errdefer pre_elide.deinit(gpa);
    if (elide_pinned_w2) {
        var est_cold_bytes: u64 = 0;
        for (0..c.layers) |li| {
            for (0..3) |pi| {
                const de = descs[li][pi];
                if (de.mixed_entries) |me| {
                    for (me) |ent| est_cold_bytes += @as(u64, ent.data_bytes) + @as(u64, ent.scale_bytes);
                } else {
                    est_cold_bytes += @as(u64, ep_len) * (de.per_expert_data + de.per_expert_scale);
                }
            }
        }
        const avail_pre = cfg.readMemAvailableGibForCtx(ctx);
        const est_cold_gib: u64 = (est_cold_bytes + (1 << 30) - 1) >> 30;
        const avail_est: ?u64 = if (avail_pre) |ag| ag -| est_cold_gib else null;
        const raw_opt: ?[]const u8 = env.path("TF_DSV41_DYNAMOE_HOT_GIB", env.Process.get(.{}, "TF_DSV41_DYNAMOE_HOT_GIB")) catch null;
        const local_gib = try cfg.parseHotGibStr(raw_opt, avail_est, cfg.parseCarveoutGibEnv());
        const hot_gib = try cfg.agreeMinHotGib(plan_link, local_gib);
        pre_elide.hot_gib_decided = true;
        pre_elide.avail_gib_at_boot = avail_est;
        pre_elide.chosen_hot_gib = hot_gib;

        if (hot_gib > 0) {
            const hi0_p = try std.fmt.allocPrintSentinel(gpa, "{s}/hot_mxfp4/layer_00.sioqhi", .{dir}, 0);
            defer gpa.free(hi0_p);
            const hi0_fd = c_io.open(hi0_p, O_RDONLY);
            if (hi0_fd >= 0) {
                _ = c_io.close(hi0_fd);
                const n_local_total: usize = @as(usize, c.layers) * ep_len;
                const layout = lru.computeSlabLayout(
                    hot_gib,
                    n_local_total,
                    c.layers,
                    MIN_LAYER_FLOOR,
                    parsed_hot_split,
                    false,
                    STAGING_SLOTS,
                );
                if (layout.active_slots >= c.layers) {
                    pre_elide.layout = layout;
                    pre_elide.sens_score = try gpa.alloc(f32, n_local_total);
                    @memset(pre_elide.sens_score, 1.0);
                    pre_elide.has_sensitivity = upload.loadSensitivityArrays(
                        gpa,
                        dir,
                        c.layers,
                        c.experts,
                        ep_lo,
                        ep_len,
                        &pre_elide.layer_psi,
                        pre_elide.sens_score,
                    );
                    pre_elide.picks = try lru.selectGlobalPrewarm(
                        gpa,
                        c.layers,
                        ep_len,
                        layout.active_slots,
                        MIN_LAYER_FLOOR,
                        pre_elide.layer_psi[0..c.layers],
                        pre_elide.sens_score,
                        parsed_pin_pct,
                    );
                    pre_elide.elided_w2_mask = try gpa.alloc(bool, n_local_total);
                    @memset(pre_elide.elided_w2_mask, false);
                    const n_use = @min(pre_elide.picks.len, layout.active_slots);
                    for (pre_elide.picks[0..n_use]) |pk| {
                        std.debug.assert(pk.pinned);
                        pre_elide.elided_w2_mask[@as(usize, pk.layer) * ep_len + pk.local_slot] = true;
                    }
                    pre_elide.active = true;
                }
            }
        }
    }
    return pre_elide;
}
