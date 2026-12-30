//! Combined CUDA contract set for `hy4_route`, `hy4_rows`, and `hy4_dfly2_glue` kernels and controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const hr = @import("hy4_route_rows_cuda");
const options = @import("contract_options");
const check = @import("check.zig");
const route_k = @import("contract_hy4_route.zig");
const rows_k = @import("contract_hy4_rows.zig");
const argmax_k = @import("contract_hy4_argmax.zig");
const sample_k = @import("contract_hy4_sample_rows.zig");
const copy_k = @import("contract_hy4_rows_copy.zig");
const ops_k = @import("contract_hy4_rows_ops.zig");
const exact_k = @import("contract_hy4_rows_exact.zig");
const dfly_k = @import("contract_hy4_dfly2.zig");
const dfly21_k = @import("contract_hy4_dfly21.zig");
const fitq2_k = @import("contract_hy4_fitq2.zig");

const g = core.contract.gates;

const ctl_img = struct {
    pub const bytes align(16) = @embedFile("fatbin_contract_controls").*;
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    rows: hr.Rows,
    route: hr.route.Route,
    dfly: hr.dfly2.Kernels,
    fitq2_mod: cuda.Module,
    dense: cuda.dense_rows.DenseRows,
    moe: cuda.moe_glue.MoeGlue,
    mla: exact_k.MlaRef,
    ctl_mod: ?cuda.Module = null,
    rows_cases: [10]rows_k.Case = undefined,
    rows_n: usize = 0,
    route_cases: [4]route_k.Case = undefined,
    route_n: usize = 0,
    argmax_cases: [3]argmax_k.Case = undefined,
    argmax_n: usize = 0,
    sample_cases: [4]sample_k.Case = undefined,
    sample_n: usize = 0,
    copy_cases: [6]copy_k.CopyCase = undefined,
    copy_n: usize = 0,
    num_cases: [6]ops_k.NumCase = undefined,
    num_n: usize = 0,
    kv_paged_cases: [2]ops_k.KvWritePagedCase = undefined,
    kv_paged_n: usize = 0,
    dfly_norm_cases: [3]dfly_k.NormCase = undefined,
    dfly_norm_n: usize = 0,
    dfly_exact_cases: [4]dfly_k.ExactCase = undefined,
    dfly_exact_n: usize = 0,
    dfly21_fusion_cases: [3]dfly21_k.Fusion012Case = undefined,
    dfly21_fusion_n: usize = 0,
    dfly21_lc_cases: [3]dfly21_k.LcPrepCase = undefined,
    dfly21_lc_n: usize = 0,
    dfly21_add_cases: [2]dfly21_k.AddScaledCase = undefined,
    dfly21_add_n: usize = 0,
    local_picks_cases: [2]fitq2_k.LocalPicksCase = undefined,
    local_picks_n: usize = 0,
    combine_local_cases: [2]fitq2_k.CombineLocalCase = undefined,
    combine_local_n: usize = 0,
    fitq2_rot_cases: [2]fitq2_k.RotInCase = undefined,
    fitq2_rot_n: usize = 0,
    fitq2_pack_cases: [2]fitq2_k.PackCase = undefined,
    fitq2_pack_n: usize = 0,
    fitq2_moe_cases: [10]fitq2_k.MoeCase = undefined,
    fitq2_moe_n: usize = 0,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var rows = try hr.Rows.load(gpu.d);
        errdefer rows.unload();
        var route = try hr.route.Route.load(gpu.d);
        errdefer route.unload();
        var dfly = try hr.dfly2.Kernels.load(gpu.d);
        errdefer dfly.unload();
        var fitq2_mod = try cuda.Module.load(gpu.d, try @import("contract_limits.zig").image("hy4_fitq2"));
        errdefer fitq2_mod.unload();
        var dense = try cuda.dense_rows.DenseRows.load(gpu.d);
        errdefer dense.unload();
        var moe = try cuda.moe_glue.MoeGlue.load(gpu.d);
        errdefer moe.unload();
        var mla = try exact_k.MlaRef.load(gpu.d);
        errdefer mla.unload();
        const ctl_mod = if (options.controls) try cuda.Module.load(gpu.d, &ctl_img.bytes) else null;
        set.* = .{ .gpa = gpu.gpa, .rows = rows, .route = route, .dfly = dfly, .fitq2_mod = fitq2_mod, .dense = dense, .moe = moe, .mla = mla, .ctl_mod = ctl_mod };
        errdefer if (set.ctl_mod) |*m| m.unload();

        set.rows_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_handle = set.rows.wide_fn, .dense = &set.dense, .tile = .wide, .ctl = null, .name = "cuda hy4_rows hy4_rows_wide" };
        set.rows_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_handle = set.rows.narrow_fn, .dense = &set.dense, .tile = .narrow, .ctl = null, .name = "cuda hy4_rows hy4_rows_narrow" };
        set.rows_n = 2;

        set.route_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = set.route.m4, .moe = &set.moe, .fault = .none, .name = "cuda hy4_route tf_hy4_route_m4" };
        set.route_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = set.route.m4_plan1, .moe = &set.moe, .fault = .none, .plan1 = true, .name = "cuda hy4_route tf_hy4_route_m4_plan1" };
        set.route_n = 2;

        set.argmax_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = set.rows.argmax_fn, .fault = .none, .name = "cuda hy4_rows hy4_rows_argmax" };
        set.argmax_n = 1;

        set.sample_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = set.rows.f32_to_bf16_fn, .mode = .f32_to_bf16, .fault = .none, .name = "cuda hy4_rows hy4_rows_f32_to_bf16" };
        set.sample_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = set.rows.interleave_bf16_fn, .mode = .interleave_bf16, .fault = .none, .name = "cuda hy4_rows hy4_rows_interleave_bf16" };
        set.sample_n = 2;

        const copy_kinds = [_]copy_k.CopyKind{ .slice_bf16, .interleave2_bf16, .slice_f32, .splice_streams, .vit_merge_gather, .vit_append_newline };
        for (copy_kinds, 0..) |kind, i| set.copy_cases[i] = .{ .rig = .{ .gpu = gpu, .s = s }, .rows = &set.rows, .kind = kind };
        set.copy_n = copy_kinds.len;

        const num_kinds = [_]ops_k.NumKind{ .comb_swiglu, .vit_qkv, .q_rope, .q_rope_mrope, .kv_write, .kv_write_ex };
        for (num_kinds, 0..) |kind, i| set.num_cases[i] = .{ .rig = .{ .gpu = gpu, .s = s }, .rows = &set.rows, .mla = &set.mla, .kind = kind };
        set.num_n = num_kinds.len;

        set.kv_paged_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .rows = &set.rows, .wrong_page = false };
        set.kv_paged_n = 1;

        const dfly_norms = [_]dfly_k.NormKind{ .dual, .fusion, .boundary };
        for (dfly_norms, 0..) |kind, i| set.dfly_norm_cases[i] = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.dfly, .kind = kind };
        set.dfly_norm_n = dfly_norms.len;

        const dfly_exacts = [_]dfly_k.ExactKind{ .extend_topk, .pick_argmax, .gather_hidden };
        for (dfly_exacts, 0..) |kind, i| set.dfly_exact_cases[i] = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.dfly, .kind = kind };
        set.dfly_exact_n = dfly_exacts.len;

        const fn_f012 = try set.dfly.mod.function("hy4_dfly_fusion_gated_add_012_s1");
        const fn_lc = try set.dfly.mod.function("hy4_dfly_lc_prep_s1");
        const fn_add = try set.dfly.mod.function("hy4_dfly_add_scaled_logits_f32");
        set.dfly21_fusion_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_f012 };
        set.dfly21_fusion_n = 1;
        set.dfly21_lc_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_lc };
        set.dfly21_lc_n = 1;
        set.dfly21_add_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_add };
        set.dfly21_add_n = 1;

        const fn_lp = try set.rows.mod.function("hy4_rows_local_picks");
        const fn_cl = try set.rows.mod.function("hy4_rows_combine_local_f32");
        const fn_rot = try set.fitq2_mod.function("tf_hy4_fitq2_rot_in");
        const fn_pk = try set.fitq2_mod.function("tf_hy4_fitq2_moe_pack");
        const fn_gu8 = try set.fitq2_mod.function("tf_hy4_fitq2_moe_gu_c8");
        const fn_gu7 = try set.fitq2_mod.function("tf_hy4_fitq2_moe_gu_c7");
        const fn_gua = try set.fitq2_mod.function("tf_hy4_fitq2_moe_gu_any");
        const fn_gue = try set.fitq2_mod.function("tf_hy4_fitq2_moe_gu_epilogue");
        const fn_dn8 = try set.fitq2_mod.function("tf_hy4_fitq2_moe_dn_c8");
        const fn_dn7 = try set.fitq2_mod.function("tf_hy4_fitq2_moe_dn_c7");
        const fn_dna = try set.fitq2_mod.function("tf_hy4_fitq2_moe_dn_any");
        const fn_dne = try set.fitq2_mod.function("tf_hy4_fitq2_moe_dn_epilogue_f32");
        set.local_picks_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_lp };
        set.local_picks_n = 1;
        set.combine_local_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_cl };
        set.combine_local_n = 1;
        set.fitq2_rot_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_rot };
        set.fitq2_rot_n = 1;
        set.fitq2_pack_cases[0] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_pk };
        set.fitq2_pack_n = 1;
        const moe_specs = [_]struct { fitq2_k.MoeStage, cuda.Function, cuda.Function, cuda.Function }{
            .{ .gu_c8, fn_gu8, fn_gu7, fn_gue },
            .{ .gu_c7, fn_gu7, fn_gu8, fn_gue },
            .{ .gu_any, fn_gua, fn_gu8, fn_gue },
            .{ .dn_c8, fn_dn8, fn_dn7, fn_dne },
            .{ .dn_c7, fn_dn7, fn_dn8, fn_dne },
            .{ .dn_any, fn_dna, fn_dn8, fn_dne },
        };
        for (moe_specs, 0..) |ms, i| set.fitq2_moe_cases[i] = .{ .rig = .{ .gpu = gpu, .s = s }, .stage = ms[0], .fn_stage = ms[1], .fn_alt = ms[2], .fn_epi = ms[3] };
        set.fitq2_moe_n = moe_specs.len;

        if (set.ctl_mod) |m| {
            const row_ctls = [_]struct { tile: hr.Tile, sym: [:0]const u8, gate: g.Gate, name: []const u8 }{
                .{ .tile = .wide, .sym = "hy4_rows_wide_bad_nan", .gate = .nonfinite, .name = "control: hy4_rows hy4_rows_wide drops NaN" },
                .{ .tile = .wide, .sym = "hy4_rows_wide_bad_repeat", .gate = .repeat, .name = "control: hy4_rows hy4_rows_wide drifts on repeat" },
                .{ .tile = .wide, .sym = "hy4_rows_wide_bad_tail", .gate = .shapes, .name = "control: hy4_rows hy4_rows_wide skips tail" },
                .{ .tile = .wide, .sym = "hy4_rows_wide_bad_sums", .gate = .sums, .name = "control: hy4_rows hy4_rows_wide sums in fp16" },
                .{ .tile = .narrow, .sym = "hy4_rows_narrow_bad_nan", .gate = .nonfinite, .name = "control: hy4_rows hy4_rows_narrow drops NaN" },
                .{ .tile = .narrow, .sym = "hy4_rows_narrow_bad_repeat", .gate = .repeat, .name = "control: hy4_rows hy4_rows_narrow drifts on repeat" },
                .{ .tile = .narrow, .sym = "hy4_rows_narrow_bad_tail", .gate = .shapes, .name = "control: hy4_rows hy4_rows_narrow skips tail" },
                .{ .tile = .narrow, .sym = "hy4_rows_narrow_bad_sums", .gate = .sums, .name = "control: hy4_rows hy4_rows_narrow sums in fp16" },
            };
            for (row_ctls) |ctl| {
                set.rows_cases[set.rows_n] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_handle = try m.function(ctl.sym), .dense = &set.dense, .tile = ctl.tile, .ctl = ctl.gate, .name = ctl.name };
                set.rows_n += 1;
            }
            set.route_cases[2] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try m.function("tf_ctl_hy4_route_high_ties"), .moe = &set.moe, .fault = .high_ties, .name = "control: hy4_route tf_hy4_route_m4 high ties" };
            set.route_cases[3] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try m.function("tf_ctl_hy4_route_distinct"), .moe = &set.moe, .fault = .distinct, .name = "control: hy4_route tf_hy4_route_m4 distinct past -inf" };
            set.route_n = 4;
            set.argmax_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try m.function("tf_ctl_hy4_argmax_bad_nan"), .fault = .bad_nan, .name = "control: hy4_rows hy4_rows_argmax drops NaN" };
            set.argmax_cases[2] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try m.function("tf_ctl_hy4_argmax_bad_tie"), .fault = .bad_tie, .name = "control: hy4_rows hy4_rows_argmax breaks ties high" };
            set.argmax_n = 3;
            set.sample_cases[2] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try m.function("tf_ctl_hy4_f32_to_bf16_bad_nan"), .mode = .f32_to_bf16, .fault = .bad_nan, .name = "control: hy4_rows hy4_rows_f32_to_bf16 drops NaN" };
            set.sample_cases[3] = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try m.function("tf_ctl_hy4_interleave_bad_nan"), .mode = .interleave_bf16, .fault = .bad_nan, .name = "control: hy4_rows hy4_rows_interleave_bf16 drops NaN" };
            set.sample_n = 4;
            set.kv_paged_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .rows = &set.rows, .wrong_page = true };
            set.kv_paged_n = 2;
            set.dfly_exact_cases[3] = .{ .rig = .{ .gpu = gpu, .s = s }, .k = &set.dfly, .kind = .extend_topk, .control = try m.function("tf_ctl_hy4_dfly_extend_topk_stale_causal") };
            set.dfly_exact_n = 4;
            set.dfly21_fusion_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_f012, .fn_ctl = set.dfly.fusion, .ctl_mode = .drop_slots_12 };
            set.dfly21_fusion_cases[2] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_f012, .fn_ctl = try m.function("tf_ctl_hy4_dfly_fusion_012_qw6"), .ctl_mode = .hardcoded_qw6 };
            set.dfly21_fusion_n = 3;
            set.dfly21_lc_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_lc, .fn_ctl = try m.function("tf_ctl_hy4_dfly_lc_prep_skip_lc"), .ctl_mode = .skip_lc };
            set.dfly21_lc_cases[2] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_lc, .fn_ctl = try m.function("tf_ctl_hy4_dfly_lc_prep_trunc_64"), .ctl_mode = .trunc_64 };
            set.dfly21_lc_n = 3;
            set.dfly21_add_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_add, .fn_ctl = try m.function("tf_ctl_hy4_dfly_add_scaled_no_scale") };
            set.dfly21_add_n = 2;
            set.local_picks_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_lp, .fn_ctl = try m.function("tf_ctl_hy4_rows_local_picks_no_neg1") };
            set.local_picks_n = 2;
            set.combine_local_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_cl, .fn_ctl = try m.function("tf_ctl_hy4_rows_combine_local_all") };
            set.combine_local_n = 2;
            set.fitq2_rot_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_rot, .fn_ctl = try m.function("tf_ctl_hy4_fitq2_rot_in_no_sign") };
            set.fitq2_rot_n = 2;
            set.fitq2_pack_cases[1] = .{ .rig = .{ .gpu = gpu, .s = s }, .fn_main = fn_pk, .wrong_elo = true };
            set.fitq2_pack_n = 2;
            set.fitq2_moe_cases[6] = .{ .rig = .{ .gpu = gpu, .s = s }, .stage = .gu_c8, .fault = .no_limit, .fn_stage = fn_gu8, .fn_alt = fn_gu7, .fn_epi = fn_gue };
            set.fitq2_moe_cases[7] = .{ .rig = .{ .gpu = gpu, .s = s }, .stage = .gu_c7, .fault = .wrong_code, .fn_stage = fn_gu7, .fn_alt = fn_gu8, .fn_epi = fn_gue };
            set.fitq2_moe_cases[8] = .{ .rig = .{ .gpu = gpu, .s = s }, .stage = .dn_c8, .fault = .zero_os, .fn_stage = fn_dn8, .fn_alt = fn_dn7, .fn_epi = fn_dne };
            set.fitq2_moe_cases[9] = .{ .rig = .{ .gpu = gpu, .s = s }, .stage = .dn_c7, .fault = .wrong_code, .fn_stage = fn_dn7, .fn_alt = fn_dn8, .fn_epi = fn_dne };
            set.fitq2_moe_n = 10;
        }
        for (set.rows_cases[0..set.rows_n]) |*x| try list.append(a, x.kernel());
        for (set.route_cases[0..set.route_n]) |*x| try list.append(a, x.kernel());
        for (set.argmax_cases[0..set.argmax_n]) |*x| try list.append(a, x.kernel());
        for (set.sample_cases[0..set.sample_n]) |*x| try list.append(a, x.kernel());
        for (set.copy_cases[0..set.copy_n]) |*x| try list.append(a, x.kernel());
        for (set.num_cases[0..set.num_n]) |*x| try list.append(a, x.kernel());
        for (set.kv_paged_cases[0..set.kv_paged_n]) |*x| try list.append(a, x.kernel());
        for (set.dfly_norm_cases[0..set.dfly_norm_n]) |*x| try list.append(a, x.kernel());
        for (set.dfly_exact_cases[0..set.dfly_exact_n]) |*x| try list.append(a, x.kernel());
        for (set.dfly21_fusion_cases[0..set.dfly21_fusion_n]) |*x| try list.append(a, x.kernel());
        for (set.dfly21_lc_cases[0..set.dfly21_lc_n]) |*x| try list.append(a, x.kernel());
        for (set.dfly21_add_cases[0..set.dfly21_add_n]) |*x| try list.append(a, x.kernel());
        for (set.local_picks_cases[0..set.local_picks_n]) |*x| try list.append(a, x.kernel());
        for (set.combine_local_cases[0..set.combine_local_n]) |*x| try list.append(a, x.kernel());
        for (set.fitq2_rot_cases[0..set.fitq2_rot_n]) |*x| try list.append(a, x.kernel());
        for (set.fitq2_pack_cases[0..set.fitq2_pack_n]) |*x| try list.append(a, x.kernel());
        for (set.fitq2_moe_cases[0..set.fitq2_moe_n]) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (set.fitq2_moe_cases[0..set.fitq2_moe_n]) |*x| x.deinit();
        for (set.fitq2_pack_cases[0..set.fitq2_pack_n]) |*x| x.deinit();
        for (set.fitq2_rot_cases[0..set.fitq2_rot_n]) |*x| x.deinit();
        for (set.combine_local_cases[0..set.combine_local_n]) |*x| x.deinit();
        for (set.local_picks_cases[0..set.local_picks_n]) |*x| x.deinit();
        for (set.dfly21_add_cases[0..set.dfly21_add_n]) |*x| x.deinit();
        for (set.dfly21_lc_cases[0..set.dfly21_lc_n]) |*x| x.deinit();
        for (set.dfly21_fusion_cases[0..set.dfly21_fusion_n]) |*x| x.deinit();
        for (set.dfly_exact_cases[0..set.dfly_exact_n]) |*x| x.deinit();
        for (set.dfly_norm_cases[0..set.dfly_norm_n]) |*x| x.deinit();
        for (set.kv_paged_cases[0..set.kv_paged_n]) |*x| x.deinit();
        for (set.num_cases[0..set.num_n]) |*x| x.deinit();
        for (set.copy_cases[0..set.copy_n]) |*x| x.deinit();
        for (set.sample_cases[0..set.sample_n]) |*x| x.deinit();
        for (set.argmax_cases[0..set.argmax_n]) |*x| x.deinit();
        for (set.route_cases[0..set.route_n]) |*x| x.deinit();
        for (set.rows_cases[0..set.rows_n]) |*x| x.deinit();
        if (set.ctl_mod) |*m| m.unload();
        set.mla.unload();
        set.moe.unload();
        set.dense.unload();
        set.dfly.unload();
        set.fitq2_mod.unload();
        set.route.unload();
        set.rows.unload();
        set.gpa.destroy(set);
    }
};
