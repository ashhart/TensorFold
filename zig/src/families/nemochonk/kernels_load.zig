//! Metal pipeline initialization and teardown for NemoChonk exact BF16 + native MXFP4 kernels.
const std = @import("std");
const mtl = @import("metal");
const Kernels = @import("kernels.zig").Kernels;
const lbf = @import("kernels_lbf11.zig");
const comp_k = @import("kernels_moe_comp.zig");
const dsa_k = @import("kernels_dsa.zig");
const exl3_k = @import("kernels_exl3.zig");

/// Loads a Metal 4 NAX pipeline only on Apple10/M5+ (tensorUnits), avoiding M1-M4 emulated matmul2d.
pub fn loadOptionalNax(comptime PipelineT: type, device: anytype, lib: anytype, name: []const u8) ?PipelineT {
    if (!device.tensorUnits()) return null;
    return PipelineT.init(device, lib, name, false) catch null;
}

pub const VisionPipelines = struct {
    scatter_vis_wide: mtl.Pipeline,
    vis_rmsnorm: mtl.Pipeline,
    vis_add_rmsnorm: mtl.Pipeline,
    vis_add_inplace: mtl.Pipeline,
    vis_rope2d_pack: mtl.Pipeline,
    vis_attn: mtl.Pipeline,
    vis_attn_nax: ?mtl.Pipeline = null,
    vis_swiglu: mtl.Pipeline,
    vis_patch_merge: mtl.Pipeline,
    vis_gelu_tanh: mtl.Pipeline,

    pub fn init(device: mtl.Device, lib: mtl.Library) !VisionPipelines {
        return .{
            .scatter_vis_wide = try mtl.Pipeline.init(device, lib, "nc_scatter_vis_wide", false),
            .vis_rmsnorm = try mtl.Pipeline.init(device, lib, "nc_vis_rmsnorm", false),
            .vis_add_rmsnorm = try mtl.Pipeline.init(device, lib, "nc_vis_add_rmsnorm", false),
            .vis_add_inplace = try mtl.Pipeline.init(device, lib, "nc_vis_add_inplace", false),
            .vis_rope2d_pack = try mtl.Pipeline.init(device, lib, "nc_vis_rope2d_pack", false),
            .vis_attn = try mtl.Pipeline.init(device, lib, "nc_vis_attn", false),
            .vis_attn_nax = loadOptionalNax(mtl.Pipeline, device, lib, "nc_vis_attn_nax"),
            .vis_swiglu = try mtl.Pipeline.init(device, lib, "nc_vis_swiglu", false),
            .vis_patch_merge = try mtl.Pipeline.init(device, lib, "nc_vis_patch_merge", false),
            .vis_gelu_tanh = try mtl.Pipeline.init(device, lib, "nc_vis_gelu_tanh", false),
        };
    }

    pub fn deinit(v: *VisionPipelines) void {
        inline for (@typeInfo(VisionPipelines).@"struct".field_names, @typeInfo(VisionPipelines).@"struct".field_types) |f, T| {
            if (T == mtl.Pipeline) @field(v, f).deinit();
            if (T == ?mtl.Pipeline) if (@field(v, f)) |p| p.deinit();
        }
    }
};

pub fn init(device: mtl.Device, lib: mtl.Library) !Kernels {
    var k: Kernels = undefined;
    k.embed_wide = try mtl.Pipeline.init(device, lib, "nc_embed_wide", false);
    k.embed_single = try mtl.Pipeline.init(device, lib, "nc_embed_one", false);
    k.wide_read_norm = try mtl.Pipeline.init(device, lib, "nc_wide_read_norm", false);
    k.wide_write_read = try mtl.Pipeline.init(device, lib, "nc_wide_write_read", false);
    k.wide_read_norm_fast = try mtl.Pipeline.init(device, lib, "nc_wide_read_norm_fast", false);
    k.wide_write_read_fast = try mtl.Pipeline.init(device, lib, "nc_wide_write_read_fast", false);
    k.wide_write = try mtl.Pipeline.init(device, lib, "nc_wide_write", false);
    k.gather_bf16_rows = try mtl.Pipeline.init(device, lib, "nc_gather_bf16_rows", false);
    k.tree_pick_draft_ids = try mtl.Pipeline.init(device, lib, "nc_tree_pick_draft_ids", false);
    k.rms_norm = try mtl.Pipeline.init(device, lib, "nc_rms_norm", false);
    k.add_rms_norm = try mtl.Pipeline.init(device, lib, "nc_add_rms_norm", false);
    k.layer_norm = try mtl.Pipeline.init(device, lib, "nc_layer_norm", false);
    k.p_concat2 = try mtl.Pipeline.init(device, lib, "nc_concat2", false);
    k.mtp_prep = try mtl.Pipeline.init(device, lib, "nc_mtp_prep", false);
    k.dual_rms_norm = try mtl.Pipeline.init(device, lib, "nc_dual_rms_norm", false);
    k.router_topk = try mtl.Pipeline.init(device, lib, "nc_router_topk", false);
    k.router_topk_plan = try mtl.Pipeline.init(device, lib, "nc_router_topk_plan", false);
    k.argmax_f32_part = try mtl.Pipeline.init(device, lib, "nc_argmax_f32_part", false);
    k.argmax_f32_join = try mtl.Pipeline.init(device, lib, "nc_argmax_f32_join", false);
    k.argmax_f32_join_n = try mtl.Pipeline.init(device, lib, "nc_argmax_f32_join_n", false);
    k.grammar_mask_f32 = try mtl.Pipeline.init(device, lib, "nc_grammar_mask_f32", false);
    k.sample_full_f32 = try mtl.Pipeline.init(device, lib, "tf_sample_full_f32", false);
    if (k.sample_full_f32.maxThreads() < 1024) return error.NemochonkSamplerThreads;

    for (0..5) |i| {
        const rb = i + 1;
        var b: [64]u8 = undefined;
        k.bf16_gemv_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_bf16_u4_gemv_bf16_r{d}", .{rb}), false);
        k.bf16_gemv_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_bf16_u4_gemv_f32_r{d}", .{rb}), false);
        k.bf16_gate_down[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_bf16_u4_gate_down_r{d}", .{rb}), false);
        k.bf16_lmhead_argmax[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_bf16_u4_lmhead_argmax_r{d}", .{rb}), false);
    }
    for (0..4) |i| {
        var b: [64]u8 = undefined;
        k.bf16_shortlist_top4[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&b, "nc_bf16_shortlist_top4_r{d}", .{i + 1}), false);
    }
    k.bf16_shortlist_top4_reduce = try mtl.Pipeline.init(device, lib, "nc_bf16_shortlist_top4_reduce", false);
    k.bf16_shortlist_top8_r1 = try mtl.Pipeline.init(device, lib, "nc_bf16_shortlist_top8_r1", false);
    k.bf16_shortlist_top8_reduce = try mtl.Pipeline.init(device, lib, "nc_bf16_shortlist_top8_reduce", false);
    const trbs = [_]u32{ 8, 12, 16 };
    for (trbs, 0..) |rb, i| {
        var tb: [64]u8 = undefined;
        k.bf16_u4_tree_bf16[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&tb, "nc_bf16_u4_tree_bf16_r{d}", .{rb}), false);
        k.bf16_u4_tree_f32[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&tb, "nc_bf16_u4_tree_f32_r{d}", .{rb}), false);
        k.bf16_u4_gate_down_tree[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&tb, "nc_bf16_u4_gate_down_r{d}", .{rb}), false);
        k.bf16_lmhead_tree[i] = try mtl.Pipeline.init(device, lib, try std.fmt.bufPrint(&tb, "nc_bf16_u4_lmhead_argmax_r{d}", .{rb}), false);
    }
    k.lbf11 = try lbf.Pipelines.load(device, lib);
    k.comp = try comp_k.Pipelines.load(device, lib);
    k.exl3 = try exl3_k.Pipelines.load(device, lib);
    k.bf16_nax_tree_bf16 = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_nax_tree_bf16");
    k.bf16_nax_tree_f32 = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_nax_tree_f32");
    k.bf16_nax_64_bf16 = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_nax_64_bf16");
    k.bf16_nax_64_f32 = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_nax_64_f32");
    k.bf16_nax_bf16 = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_nax_direct_bf16");
    k.bf16_nax_f32 = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_nax_direct_f32");
    k.bf16_lmh_nax16_argmax = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_lmh_nax16_argmax");
    k.bf16_nax_gate_down = loadOptionalNax(mtl.Pipeline, device, lib, "nc_bf16_nax_gate_down");
    k.bf16_thin_n_bf16 = try mtl.Pipeline.init(device, lib, "nc_bf16_thin_n_bf16", false);
    k.bf16_thin_n_f32 = try mtl.Pipeline.init(device, lib, "nc_bf16_thin_n_f32", false);

    k.xp_w1_r1 = try mtl.Pipeline.init(device, lib, "nc_xp_w1_r1", false);
    k.xp_w2_r1 = try mtl.Pipeline.init(device, lib, "nc_xp_w2_r1", false);
    k.xp_w1_r1_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w1_r1_slab", false);
    k.xp_w2_r1_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w2_r1_slab", false);
    k.xp_combine_norm_r1 = try mtl.Pipeline.init(device, lib, "nc_xp_combine_norm_r1", false);
    k.route_plan = try mtl.Pipeline.init(device, lib, "nc_route_plan", false);
    k.route_plan_p4 = try mtl.Pipeline.init(device, lib, "nc_route_plan_p4", false);
    k.xp_gather_x = try mtl.Pipeline.init(device, lib, "nc_xp_gather_x", false);
    k.xp_w1_rp4 = try mtl.Pipeline.init(device, lib, "nc_xp_w1_rp4", false);
    k.xp_w2_rp4 = try mtl.Pipeline.init(device, lib, "nc_xp_w2_rp4", false);
    k.xp_w1_rp5_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w1_rp5_slab", false);
    k.xp_w2_rp5_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w2_rp5_slab", false);
    k.xp_w1_m14_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w1_m14_slab", false);
    k.xp_w2_m14_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w2_m14_slab", false);
    k.xp_w2_m18_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w2_m18_slab", false);
    k.xp_w1_nax_b32[0] = loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_w1_nax8_b32");
    k.xp_w1_nax_b32[1] = loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_w1_nax16_b32");
    k.xp_w2_nax_b32[0] = loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_w2_nax8_b32");
    k.xp_w2_nax_b32[1] = loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_w2_nax16_b32");
    k.xp_w1_gemv4_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w1_gemv4_slab", false);
    k.xp_w2_gemv2_slab = try mtl.Pipeline.init(device, lib, "nc_xp_w2_gemv2_slab", false);
    k.xp_w1_nax = loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_w1_nax");
    k.xp_w2_nax = loadOptionalNax(mtl.Pipeline, device, lib, "nc_xp_w2_nax");
    const tms = [_]u32{ 8, 16, 32, 48, 64, 96, 128 };
    for (tms, 0..) |tm, i| {
        var b: [64]u8 = undefined;
        k.xp_w1_nax_slab[i] = loadOptionalNax(mtl.Pipeline, device, lib, try std.fmt.bufPrint(&b, "nc_xp_w1_nax{d}_slab", .{tm}));
        k.xp_w2_nax_slab[i] = loadOptionalNax(mtl.Pipeline, device, lib, try std.fmt.bufPrint(&b, "nc_xp_w2_nax{d}_slab", .{tm}));
    }
    k.xp_combine_norm = try mtl.Pipeline.init(device, lib, "nc_xp_combine_norm", false);

    k.gdp_dec = try mtl.Pipeline.init(device, lib, "nc_gdp_dec", false);
    k.gdp_dec_fast = try mtl.Pipeline.init(device, lib, "nc_gdp_dec_fast", false);
    k.gdp_dec8_wv = try mtl.Pipeline.init(device, lib, "nc_gdp_dec8_wv", false);
    k.gdp_onorm_2d = try mtl.Pipeline.init(device, lib, "nc_gdp_onorm_2d", false);
    k.gdp_dec4_commit = try mtl.Pipeline.init(device, lib, "nc_gdp_dec4_commit", false);
    k.gdp_onorm_tail = try mtl.Pipeline.init(device, lib, "nc_gdp_onorm_tail", false);
    k.gdp_conv = try mtl.Pipeline.init(device, lib, "nc_gdp_conv", false);
    k.gdp_state = try mtl.Pipeline.init(device, lib, "nc_gdp_state", false);
    k.gdp_onorm = try mtl.Pipeline.init(device, lib, "nc_gdp_onorm", false);
    k.gdp_chunk_qkv = loadOptionalNax(mtl.Pipeline, device, lib, "nc_gdp_chunk_qkv");
    k.gdp_chunk_wy = loadOptionalNax(mtl.Pipeline, device, lib, "nc_gdp_chunk_wy");
    k.gdp_chunk_recur_nax = loadOptionalNax(mtl.Pipeline, device, lib, "nc_gdp_chunk_recur_nax");
    k.gdp_tree_conv = try mtl.Pipeline.init(device, lib, "nc_gdp_tree_conv", false);
    k.gdp_tree_step = try mtl.Pipeline.init(device, lib, "nc_gdp_tree_step", false);
    k.gdp_tree_step_r8 = try mtl.Pipeline.init(device, lib, "nc_gdp_tree_step_r8", false);
    k.gdp_tree_onorm = try mtl.Pipeline.init(device, lib, "nc_gdp_tree_onorm", false);
    k.gdp_tree_commit = try mtl.Pipeline.init(device, lib, "nc_gdp_tree_commit", false);

    k.dsa_kv_ix_write = try mtl.Pipeline.init(device, lib, "nc_dsa_kv_ix_write", false);
    k.dsa_ix_scores = try mtl.Pipeline.init(device, lib, "nc_dsa_ix_scores", false);
    k.dsa_ix_scores_nax = loadOptionalNax(mtl.Pipeline, device, lib, "nc_dsa_ix_scores_nax");
    k.dsa_ix_topk = try mtl.Pipeline.init(device, lib, "nc_dsa_ix_topk", false);
    k.dsa_mqa_direct = try mtl.Pipeline.init(device, lib, "nc_dsa_mqa_direct", false);
    k.dsa_mqa_nax = loadOptionalNax(mtl.Pipeline, device, lib, "nc_dsa_mqa_nax");
    k.dsa_mqa_nax_sparse = loadOptionalNax(mtl.Pipeline, device, lib, "nc_dsa_mqa_nax_sparse");
    k.dsa_mqa_attend = try mtl.Pipeline.init(device, lib, "nc_dsa_mqa_attend", false);
    k.dsa_mqa_merge = try mtl.Pipeline.init(device, lib, "nc_dsa_mqa_merge", false);
    k.dsa_tree_mqa_split = try mtl.Pipeline.init(device, lib, "nc_dsa_tree_mqa_split", false);
    k.dsa_tree_mqa_merge = try mtl.Pipeline.init(device, lib, "nc_dsa_tree_mqa_merge", false);
    k.dsa_tree_commit_kv = try mtl.Pipeline.init(device, lib, "nc_dsa_tree_commit_kv", false);

    k.vis = try VisionPipelines.init(device, lib);
    k.dsa_long = try dsa_k.Pipelines.load(device, lib);
    k.sioq = try @import("sioq.zig").Pipelines.init(device, lib);
    return k;
}

pub fn deinit(k: *Kernels) void {
    k.sioq.deinit();
    k.vis.deinit();
    k.lbf11.deinit();
    k.comp.deinit();
    k.dsa_long.deinit();
    k.exl3.deinit();
    for (0..3) |i| k.bf16_lmhead_tree[i].deinit();
    inline for (@typeInfo(Kernels).@"struct".field_names, @typeInfo(Kernels).@"struct".field_types) |f, T| {
        if (T == mtl.Pipeline) @field(k, f).deinit();
        if (T == ?mtl.Pipeline) if (@field(k, f)) |p| p.deinit();
        if (T == [4]mtl.Pipeline or T == [5]mtl.Pipeline) for (@field(k, f)) |p| p.deinit();
        if (T == [2]?mtl.Pipeline or T == [7]?mtl.Pipeline) for (@field(k, f)) |opt| if (opt) |p| p.deinit();
    }
}

test "nemochonk NAX loader skips emulated matmul2d pipelines on M1-M4 (tensorUnits=false) and loads on M5+" {
    const FakeDevice = struct {
        has_nax: bool,
        pub fn tensorUnits(self: @This()) bool {
            return self.has_nax;
        }
    };
    const Counter = struct {
        calls: usize = 0,
    };
    const FakePipe = struct {
        tag: u32 = 1,
        pub fn init(_: FakeDevice, c: *Counter, _: []const u8, _: bool) !@This() {
            c.calls += 1;
            return .{};
        }
    };
    var m3_calls: Counter = .{};
    try std.testing.expect(loadOptionalNax(FakePipe, FakeDevice{ .has_nax = false }, &m3_calls, "nc_gdp_chunk_recur_nax") == null);
    try std.testing.expectEqual(@as(usize, 0), m3_calls.calls);

    var m5_calls: Counter = .{};
    try std.testing.expect(loadOptionalNax(FakePipe, FakeDevice{ .has_nax = true }, &m5_calls, "nc_gdp_chunk_recur_nax") != null);
    try std.testing.expectEqual(@as(usize, 1), m5_calls.calls);

    for ([_][]const u8{ @embedFile("kernels_load.zig"), @embedFile("kernels_lbf11.zig"), @embedFile("kernels_dsa.zig"), @embedFile("kernels_exl3.zig"), @embedFile("dflash2_kernels.zig") }) |src| {
        var it = std.mem.splitScalar(u8, src, '\n');
        while (it.next()) |line| {
            const trimmed = std.mem.trimStart(u8, line, " \t");
            if (std.mem.startsWith(u8, trimmed, "test \"")) break;
            if (std.mem.startsWith(u8, trimmed, "//")) continue;
            if (std.mem.indexOf(u8, trimmed, "mtl.Pipeline." ++ "init(") != null and
                (std.mem.indexOf(u8, trimmed, "nax") != null or std.mem.indexOf(u8, trimmed, "nc_df2_ws") != null))
            {
                return error.UnguardedNaxPipelineLoad;
            }
        }
    }
}
