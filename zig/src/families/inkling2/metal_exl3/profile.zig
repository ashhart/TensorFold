//! Chip-aware and RAM-aware Inkling 2 Mini Metal EXL3 execution profile (pure value struct, no environment mutation).
const std = @import("std");
const env = @import("sys").environment;

pub const gib: u64 = 1 << 30;
pub const prompt_rows_32gb: u32 = 4096;
pub const prompt_rows_24gb: u32 = 512;
pub const prompt_rows_16gb: u32 = 128;
pub const prompt_rows_bare: u32 = 512;

pub const Profile = struct {
    // Master mode
    fast: bool = true,
    tensor_units: bool = false,

    // Portable 0-ULP Metal 3+ fast paths (ON when fast == true; OFF when TF_INK_FAST_PROFILE=0)
    prompt_rows: u32 = prompt_rows_32gb,
    split_cb: u32 = 4,
    router_wide: bool = true,
    attn_gqa3: bool = true,
    attn_gqa3_v2: bool = true,
    attn_gqa3_v2_direct: bool = true,
    fuse_ungated_norm: bool = true,
    fuse_rel_prep: bool = true,
    fuse_kv_conv_prep: bool = true,
    fuse_mlp_post: bool = true,
    prefill_loop_w7: bool = true,
    prefill_one_tg: bool = true,
    prefill_conv_fast: bool = true,
    decode_cb_batch: bool = true,
    loop_decode_w8: bool = true,
    exl3_aux_w9: bool = true,
    tree_conv_fuse_w10: bool = true,
    gnr_gated_w10: bool = true,
    prep_w10: bool = true,
    exl3_epi: bool = true,
    exl3_gu_par: bool = true,
    exl3_rot_hoist: bool = true,
    exl3_rot_row: bool = true,
    exl3_fuse_swiglu_rot: bool = true,
    units_const_cb: bool = true,

    // Portable DFlash2 fast paths (ON when fast == true; OFF when bare)
    df2_trim: bool = true,
    df2_from_clamp: bool = true,
    df2_one_cb: bool = true,
    df2_batch_attend: bool = true,
    df2_fast_topk: bool = true,
    df2_q4: bool = true,
    df2_q4_head: bool = true,
    df2_fast_hold: bool = true,
    df2_fuse_cb: bool = true,
    df2_fuse_ops: bool = true,
    prefill_warm_drafter: bool = true,

    // Drafter-only tuning defaults (overridden by registered env vars if explicitly set)
    draft_max_lanes: u32 = 12,
    shared_drafts: u32 = 7,
    df2_tree: bool = true,
    df2_tree_budget: u32 = 8,
    df2_floor: ?f64 = 0.4,
    df2_vocab: ?[]const u8 = null,

    // M5+ tensor-unit 0-ULP fast paths (ON iff fast == true and tensor_units == true)
    k2_fast: bool = false,
    k3_fast: bool = false,
    k4_fast: bool = false,
    k6_fast: bool = false,
    units_per_halves: bool = false,
    par_reduce: bool = false,
    units_v3: bool = false,
    exl3_decode_small_m: bool = false,
    df2_q4_8kb: bool = false,
    prefill_attn_m5u: bool = false,
    prefill_attn_w4: bool = false,
    exl3_prefill_w6: bool = false,
    exl3_prefill_group_par: bool = false,
    exl3_prefill_epi_fast: bool = false,

    pub fn bare() Profile {
        return .{
            .fast = false,
            .tensor_units = false,
            .prompt_rows = prompt_rows_bare,
            .split_cb = 0,
            .router_wide = false,
            .attn_gqa3 = false,
            .attn_gqa3_v2 = false,
            .attn_gqa3_v2_direct = false,
            .fuse_ungated_norm = false,
            .fuse_rel_prep = false,
            .fuse_kv_conv_prep = false,
            .fuse_mlp_post = false,
            .prefill_loop_w7 = false,
            .prefill_one_tg = false,
            .prefill_conv_fast = false,
            .decode_cb_batch = false,
            .loop_decode_w8 = false,
            .exl3_aux_w9 = false,
            .tree_conv_fuse_w10 = false,
            .gnr_gated_w10 = false,
            .prep_w10 = false,
            .exl3_epi = true,
            .exl3_gu_par = false,
            .exl3_rot_hoist = false,
            .exl3_rot_row = false,
            .exl3_fuse_swiglu_rot = false,
            .units_const_cb = false,
            .df2_trim = false,
            .df2_from_clamp = false,
            .df2_one_cb = false,
            .df2_batch_attend = false,
            .df2_fast_topk = false,
            .df2_q4 = false,
            .df2_q4_head = false,
            .df2_fast_hold = false,
            .df2_fuse_cb = false,
            .df2_fuse_ops = false,
            .prefill_warm_drafter = false,
            .draft_max_lanes = 0,
            .shared_drafts = 3,
            .df2_tree = false,
            .df2_tree_budget = 8,
            .df2_floor = null,
            .df2_vocab = null,
        };
    }

    /// Selects prefill chunk width from host RAM so 16 GB and 24 GB Macs boot cleanly without flags.
    pub fn promptRowsForRam(fast_profile: bool, ram_bytes: u64) u32 {
        if (!fast_profile) return prompt_rows_bare;
        if (ram_bytes == 0 or ram_bytes >= 32 * gib) return prompt_rows_32gb;
        if (ram_bytes >= 20 * gib) return prompt_rows_24gb;
        return prompt_rows_16gb;
    }

    /// The prompt chunks TF_INK_PROMPT_ROWS may choose: whole 128-row query tiles the scratch can hold.
    pub fn promptRowsChoice(rows: u32) bool {
        return rows == 128 or rows == 512 or rows == 1024 or rows == 2048 or rows == 4096;
    }

    pub fn resolve(fast_profile: bool, tensor_units: bool, ram_bytes: u64) Profile {
        if (!fast_profile) return bare();
        var p: Profile = .{
            .fast = true,
            .tensor_units = tensor_units,
            .prompt_rows = promptRowsForRam(true, ram_bytes),
        };
        if (tensor_units) {
            p.k2_fast = true;
            p.k3_fast = true;
            p.k4_fast = true;
            p.k6_fast = true;
            p.units_per_halves = true;
            p.par_reduce = true;
            p.units_v3 = true;
            p.exl3_decode_small_m = true;
            p.df2_q4_8kb = true;
            p.prefill_attn_m5u = true;
            p.prefill_attn_w4 = true;
            p.exl3_prefill_w6 = true;
            p.exl3_prefill_group_par = true;
            p.exl3_prefill_epi_fast = true;
        }
        return p;
    }

    /// Convenience resolver for >= 32 GiB hosts (ram_bytes = 0).
    pub fn resolveForChip(fast_profile: bool, tensor_units: bool) Profile {
        return resolve(fast_profile, tensor_units, 0);
    }

    /// Pure filesystem probe for bundled df2-vocab-32k.u32; allocates result in `a` on hit.
    pub fn detectDf2Vocab(a: std.mem.Allocator, io: std.Io, model_dir: []const u8, drafter_dir: ?[]const u8) ?[]const u8 {
        const base = drafter_dir orelse model_dir;
        if (std.fmt.allocPrint(a, "{s}/df2-vocab-32k.u32", .{base})) |cand| {
            if (std.Io.Dir.cwd().access(io, cand, .{})) |_| return cand else |_| a.free(cand);
        } else |_| {}
        if (std.fmt.allocPrint(a, "{s}/dflash2/df2-vocab-32k.u32", .{model_dir})) |cand| {
            if (std.Io.Dir.cwd().access(io, cand, .{})) |_| return cand else |_| a.free(cand);
        } else |_| {}
        return null;
    }

    /// Reads TF_INK_FAST_PROFILE plus drafter-only overrides from the registry (never mutates process env).
    pub fn fromEnv(
        a: std.mem.Allocator,
        io: std.Io,
        model_dir: []const u8,
        drafter_dir: ?[]const u8,
        tensor_units: bool,
        ram_bytes: u64,
    ) !Profile {
        const fast = try env.read(bool, "TF_INK_FAST_PROFILE", true);
        var p = resolve(fast, tensor_units, ram_bytes);
        if (fast) if (try env.read(?u32, "TF_INK_PROMPT_ROWS", null)) |rows| {
            if (!promptRowsChoice(rows)) return error.InvalidEnvironment;
            p.prompt_rows = rows;
        };
        if (env.rawText("TF_INK_DRAFT_MAX_LANES")) |raw| if (std.mem.trim(u8, raw, " \t").len > 0) {
            p.draft_max_lanes = try env.read(u32, "TF_INK_DRAFT_MAX_LANES", p.draft_max_lanes);
        };
        p.shared_drafts = std.math.clamp(try env.read(u32, "TF_INK_SHARED_DRAFTS", p.shared_drafts), 1, 7);
        p.df2_tree = try env.read(bool, "TF_INK_DF2_TREE", p.df2_tree);
        p.df2_tree_budget = try env.read(u32, "TF_INK_DF2_TREE_BUDGET", p.df2_tree_budget);
        if (try env.read(?f32, "TF_INK_DF2_FLOOR", null)) |f| {
            p.df2_floor = @as(f64, f);
        } else if (env.rawText("TF_INK_DF2_FLOOR") != null) {
            p.df2_floor = null;
        }
        if (env.rawText("TF_INK_DF2_VOCAB")) |v| {
            const trimmed = std.mem.trim(u8, v, " \t\r\n");
            if (trimmed.len > 0) p.df2_vocab = trimmed;
        } else if (fast) {
            p.df2_vocab = detectDf2Vocab(a, io, model_dir, drafter_dir);
        }
        return p;
    }
};

test "Profile resolves bare, M1-M4 portable, M5+ tensor-unit, and RAM-aware prompt rows" {
    const b = Profile.bare();
    try std.testing.expect(!b.fast);
    try std.testing.expect(!b.tensor_units);
    try std.testing.expectEqual(@as(u32, 512), b.prompt_rows);
    try std.testing.expectEqual(@as(u32, 0), b.split_cb);
    try std.testing.expectEqual(@as(u32, 0), b.draft_max_lanes);
    try std.testing.expectEqual(@as(u32, 3), b.shared_drafts);
    try std.testing.expect(!b.df2_tree);
    try std.testing.expect(b.df2_floor == null);
    try std.testing.expect(b.exl3_epi);
    try std.testing.expect(!b.units_v3);

    const m4_16 = Profile.resolve(true, false, 16 * gib);
    try std.testing.expect(m4_16.fast and !m4_16.tensor_units);
    try std.testing.expectEqual(@as(u32, 128), m4_16.prompt_rows);
    try std.testing.expect(m4_16.attn_gqa3 and m4_16.attn_gqa3_v2 and m4_16.attn_gqa3_v2_direct);
    try std.testing.expect(m4_16.df2_q4 and m4_16.df2_q4_head and m4_16.df2_fuse_ops and m4_16.df2_fast_hold);
    try std.testing.expect(!m4_16.units_v3 and !m4_16.prefill_attn_m5u and !m4_16.exl3_prefill_w6 and !m4_16.df2_q4_8kb);

    const m5_24 = Profile.resolve(true, true, 24 * gib);
    try std.testing.expect(m5_24.fast and m5_24.tensor_units);
    try std.testing.expectEqual(@as(u32, 512), m5_24.prompt_rows);
    try std.testing.expect(m5_24.units_v3 and m5_24.prefill_attn_m5u and m5_24.prefill_attn_w4 and m5_24.exl3_prefill_w6);
    try std.testing.expect(m5_24.exl3_prefill_group_par and m5_24.exl3_prefill_epi_fast and m5_24.df2_q4_8kb);

    const m5_36 = Profile.resolve(true, true, 36 * gib);
    try std.testing.expectEqual(@as(u32, 4096), m5_36.prompt_rows);
    try std.testing.expectEqual(@as(u32, 4096), Profile.resolveForChip(true, false).prompt_rows);
    try std.testing.expectEqual(@as(u32, 512), Profile.resolve(false, true, 16 * gib).prompt_rows);
    for ([_]u32{ 128, 512, 1024, 2048, 4096 }) |rows| try std.testing.expect(Profile.promptRowsChoice(rows));
    for ([_]u32{ 0, 64, 256, 640, 3000, 8192 }) |rows| try std.testing.expect(!Profile.promptRowsChoice(rows));
}
