//! GPU test runner for the CUDA runtime: `tf-cuda-test <command> [args]`, PASS/FAIL/RESULT lines, exit 1 on failure.

const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const dump = @import("byte_dump.zig");
const runtime_tests = @import("runtime_tests.zig");
const bench = @import("bench.zig");
const oracle_tests = @import("oracle_tests.zig");
const libs_tests = @import("libs_tests.zig");
const rank_scatter_tests = @import("rank_scatter_tests.zig");
const roce_gather_tests = @import("roce_gather_tests.zig");
const sample_tests = @import("sample_tests.zig");
const sample_nucleus_tests = @import("sample_nucleus_tests.zig");
const glue_tests = @import("glue_tests.zig");
const request_starts = @import("request_start_checks.zig");
const resume_tests = @import("resume_tests.zig");
const prompt_cuts = @import("prompt_cuts.zig");
const shared_fork = @import("shared_fork.zig");
const grouped_tests = @import("grouped_tests.zig");
const fp8_tests = @import("fp8_tests.zig");
const mxfp8_tests = @import("mxfp8_tests.zig");
const projection_f32_tests = @import("projection_f32_tests.zig");
const fp8_experts_tests = @import("fp8_experts_tests.zig");
const nvfp4_experts_tests = @import("nvfp4_experts_tests.zig");
const quant_ref_tests = @import("quant_ref_tests.zig");
const glm_ref_tests = @import("glm_ref_tests.zig");
const affine8_tests = @import("affine8_tests.zig");
const native_fp_tests = @import("native_fp_tests.zig");
const affine4_decode_tests = @import("affine4_decode_tests.zig");
const absorb_batch_tests = @import("absorb_batch_tests.zig");
const wide_rounds_tests = @import("wide_rounds_tests.zig");
const w4a8_tests = @import("w4a8_tests.zig");
const glm_exl3_tests = @import("glm_exl3_tests.zig");
const glm_kda_pad_check = @import("glm_kda_pad_check.zig");
const glm_vision_tests = @import("glm_vision_tests.zig");
const glm_index_check = @import("glm_index_check.zig");
const glm_index_share_check = @import("glm_index_share_check.zig");
const carveout_tests = @import("carveout_tests.zig");
const nvfp4_tests = @import("nvfp4_tests.zig");
const modelopt_tests = @import("modelopt_tests.zig");
const prompt16_smallm_tests = @import("prompt16_smallm_tests.zig");
const experts3_tests = @import("experts3_tests.zig");
const moe_tests = @import("moe_tests.zig");
const ck_tests = @import("ck_tests.zig");
const train_pack = @import("train_pack.zig");
const exlr8_tests = @import("exlr8_tests.zig");
const exlr8_dense_tests = @import("exlr8_dense_tests.zig");
const norms_tests = @import("norms_tests.zig");
const norm_rows_tests = @import("norm_rows_tests.zig");
const norm_tail_tests = @import("norm_tail_tests.zig");
const embed_tests = @import("embed_tests.zig");
const pocket_tests = @import("pocket_tests.zig");
const recapture_tests = @import("recapture_tests.zig");
const contract_tests = @import("contract_tests.zig");
const qmm_prefill_many_contract = @import("contract_qmm_prefill_many.zig");
const lfm2_attention_tests = @import("lfm2_attention_tests.zig");
const lfm2_kernel_tests = @import("lfm2_kernel_tests.zig");
const lfm2_vision_tests = @import("lfm2_vision_tests.zig");
const radio_tests = @import("radio_tests.zig");
const glm_lanes_tests = @import("glm_lanes_tests.zig");
const glm_pair_tests = @import("glm_pair_tests.zig");
const glm_split_tests = @import("glm_split_tests.zig");
const glm_keep_seqs_tests = @import("glm_keep_seqs_tests.zig");
const glm_cap_tests = @import("glm_cap_tests.zig");
const glm_solo_tests = @import("glm_solo_tests.zig");
const glm_multifill_check = @import("glm_multifill_check.zig");
const glm_paged_tests = @import("glm_paged_tests.zig");
const glm_kv_host_slots = @import("glm_kv_host_slots.zig");
const glm_tap_tests = @import("glm_tap_tests.zig");
const glm_synth = @import("glm_synth.zig");
const tree_round_tests = @import("tree_round_tests.zig");
const tree_tests = @import("tree_tests.zig");
const block_tests = @import("block_tests.zig");
const act_rows_tests = @import("act_rows_tests.zig");
const gdn_prep_tests = @import("gdn_prep_tests.zig");
const qk_rows_tests = @import("qk_rows_tests.zig");
const window_tests = @import("window_tests.zig");
const window_rows_tests = @import("window_rows_tests.zig");
const window_pages512_tests = @import("window_pages512_tests.zig");
const window_bench = @import("window_bench.zig");
const moe_glue_tests = @import("moe_glue_tests.zig");
const dense_rows_tests = @import("dense_rows_tests.zig");
const experts_rows_tests = @import("experts_rows_tests.zig");
const route_rows_tests = @import("route_rows_tests.zig");
const flashnext_model_rank_tests = @import("flashnext_model_rank_tests.zig");
const flashnext_fidelity_tests = @import("flashnext_fidelity_tests.zig");
const flashnext_window_tests = @import("flashnext_window_tests.zig");
const flashnext_reduced_slice_tests = @import("flashnext_reduced_slice_tests.zig");
const flashnext_windows_tests = @import("flashnext_windows_tests.zig");
const flashnext_mtp_parity_tests = @import("flashnext_mtp_parity_tests.zig");
const flashnext_score_tests = @import("flashnext_score_tests.zig");
const flashnext_rank_tests = @import("flashnext_rank_tests.zig");
const flashnext_draft_affine_tests = @import("flashnext_draft_affine_tests.zig");
const flashnext_shared_tests = @import("flashnext_shared_tests.zig");
const flashnext_nvfp4_tp_tests = @import("flashnext_nvfp4_tp_tests.zig");
const flashnext_fp8_experts_tests = @import("flashnext_fp8_experts_tests.zig");
const nvfp4_fact_tests = @import("nvfp4_fact_tests.zig");
const nvfp4_b32_tests = @import("nvfp4_b32_tests.zig");
const lane_half_tests = @import("lane_half_tests.zig");
const flashnext_dense_hc_tests = @import("flashnext_dense_hc_tests.zig");
const flashnext_hc_tests = @import("flashnext_hc_tests.zig");
const flashnext_attn_tests = @import("flashnext_attn_tests.zig");
const ggml_tests = @import("ggml_tests.zig");
const paged_tests = @import("paged_tests.zig");
const glm_loader_gate = @import("glm_loader_gate.zig");
const glm_fp8g_shares = @import("glm_fp8g_shares.zig");
const gdn_back_tests = @import("gdn_back_tests.zig");
const q4_back_tests = @import("q4_back_tests.zig");
const moe_back_tests = @import("moe_back_tests.zig");
const fn_moe_back_tests = @import("fn_moe_back_tests.zig");
const attn_back_tests = @import("attn_back_tests.zig");
const fn_hc_back_tests = @import("fn_hc_back_tests.zig");
const fn_pocket_tests = @import("fn_pocket_tests.zig");
const kolibri_tests = @import("kolibri_tests.zig");
const dory_tests = @import("dory_tests.zig");
const kolibri_layer_tests = @import("kolibri_layer_tests.zig");
const kolibri11_sparse = @import("kolibri11_sparse.zig");
const aot_fallback_tests = @import("aot_fallback_tests.zig");
const qwen_draft_frames = @import("qwen_draft_frames.zig");
const ripple = @import("ripple_commands.zig");
const usage = @import("main_usage.zig").usage ++ @import("ling_cmds.zig").usage;

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    var driver = try cuda.Driver.open();
    defer driver.close();
    if (try @import("contract_jobs.zig").parent(init, &driver, args)) |code| return code;
    var ctx = try cuda.Context.init(&driver, @import("contract_jobs.zig").device(init.gpa, args));
    defer ctx.deinit();
    const gpu: check.Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = init.gpa, .io = init.io };
    const cmd = args[1];
    const rest = args[2..];
    try dump.begin(init.gpa, cmd);
    run(gpu, cmd, rest) catch |e| {
        if (std.mem.eql(u8, cmd, "cached-plans-tp2")) cuda.tp_watch.fatal(@errorName(e));
        std.debug.print("FAIL {s}: {t}\n", .{ cmd, e });
        try dump.end(init.gpa, cmd, false);
        return 1;
    };
    try dump.end(init.gpa, cmd, true);
    return 0;
}

fn arg(rest: []const [:0]const u8, i: usize) ![]const u8 {
    if (i >= rest.len) {
        std.debug.print("{s}", .{usage});
        return error.MissingArgument;
    }
    return rest[i];
}

fn compileInkling2Contracts() !void {
    const shape: @import("core").contract.spec.Shape = .{ .rows = 1, .n = 2304, .k = 2 };
    const a: std.mem.Allocator = undefined;
    const gpu: check.Gpu = undefined;
    const stream: cuda.Stream = undefined;
    var list: std.ArrayList(@import("core").contract.gates.Kernel) = .empty;
    const set = try @import("contract_inkling2.zig").Set.init(gpu, stream, a, &list, undefined);
    set.deinit();
    var rig: @import("contract_rig.zig").Rig = undefined;
    const rng: std.Random = undefined;
    var mix: @import("contract_inkling2_ops_mix.zig").Mix = undefined;
    _ = try mix.prepare(a, &rig, shape, .random, rng);
    try mix.run(&rig);
    _ = try mix.replaced(&rig);
    const sums: @import("contract_inkling2_ops_ref.zig").Sums = undefined;
    const solved: []@import("contract_inkling2_ops_ref.zig").Iv = undefined;
    try mix.solve(a, sums, solved);
    var modelopt: @import("contract_inkling2_modelopt.zig").ModelOpt = undefined;
    _ = try modelopt.prepare(shape, .random, 0);
    try modelopt.run();
    _ = modelopt.kernel();
    _ = modelopt.count();
    const want: []f64 = undefined;
    const mag: []f64 = undefined;
    try modelopt.reference(want, mag);
}

fn compileContractGlue() !void { // the contract glue's device path, built with the runner: prepare through the vtable
    const cores = std.Thread.getCpuCount() catch 1;
    if (cores != 0) return;
    var g: @import("contract_flashnext_glue.zig").Glue = undefined;
    g.kind = .chain;
    const kernels = [_]@import("core").contract.gates.Kernel{g.kernel()};
    for (kernels) |k| _ = try k.vt.prepare(k.ctx, .{ .rows = 0, .n = 0, .k = 0 }, .random, 0);
    try compileInkling2Contracts();
}
fn run(gpu: check.Gpu, cmd: []const u8, rest: []const [:0]const u8) !void {
    if (std.mem.eql(u8, cmd, "qwen4-dflash2-rope")) {
        if (rest.len != 0) return error.Qwen4DeviceArguments;
        return @import("qwen4_dflash2_rope.zig").run(gpu);
    }
    if (std.mem.eql(u8, cmd, "qwen4-exl3-contract")) {
        if (rest.len != 0) return error.Qwen4DeviceArguments;
        return @import("contract_weight_only_suite.zig").exl3(gpu);
    }
    if (std.mem.eql(u8, cmd, "qwen4-mtp-fp8")) {
        if (rest.len != 1) return error.Qwen4DeviceArguments;
        return @import("qwen4_mtp_fp8.zig").run(gpu, rest[0]);
    }
    if (std.mem.eql(u8, cmd, "qwen4-exl3-logits")) {
        if (rest.len != 2) return error.Qwen4DeviceArguments;
        return @import("qwen4_exl3_logits.zig").run(gpu, rest[0], rest[1]);
    }
    if (try @import("ling_cmds.zig").run(gpu, cmd, rest)) return;
    if (std.mem.eql(u8, cmd, "qwen4")) {
        if (rest.len != 0) return error.Qwen4DeviceArguments;
        return @import("qwen4_tests.zig").run(gpu);
    }
    if (std.mem.eql(u8, cmd, "qwen4-fast-verify")) {
        if (rest.len != 0) return error.Qwen4DeviceArguments;
        return @import("qwen4_fast_verify.zig").run(gpu);
    }
    if (std.mem.eql(u8, cmd, "qwen4-fast-projection")) {
        if (rest.len != 0) return error.Qwen4DeviceArguments;
        return @import("contract_weight_only_fast.zig").run(gpu);
    }
    if (std.mem.eql(u8, cmd, "sample-adversarial")) return sample_nucleus_tests.adversarial(gpu);
    if (std.mem.eql(u8, cmd, "sample-bench")) return sample_nucleus_tests.bench(gpu);
    if (std.mem.eql(u8, cmd, "compile-contract-glue")) return compileContractGlue();
    if (std.mem.eql(u8, cmd, "qwen-loop-mtp")) return @import("qwen_loop_mtp_check.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-draft-frames")) {
        if (rest.len != 4) return error.FrameGateArguments;
        return qwen_draft_frames.run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    }
    if (std.mem.eql(u8, cmd, "experts-rows")) return experts_rows_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "route-rows")) return route_rows_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "nan-safety")) return @import("nan_safety_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-fidelity-single")) return flashnext_fidelity_tests.runSingle(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), false);
    if (std.mem.eql(u8, cmd, "flashnext-fidelity-single-serial")) return flashnext_fidelity_tests.runSingle(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), true);
    if (std.mem.eql(u8, cmd, "flashnext-fidelity-rank")) return flashnext_fidelity_tests.run(gpu, try arg(rest, 0), try std.fmt.parseInt(usize, try arg(rest, 1), 10), try std.fmt.parseInt(u16, try arg(rest, 2), 10), try arg(rest, 3), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "flashnext-windows")) return flashnext_windows_tests.run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "flashnext-mtp-parity")) return flashnext_mtp_parity_tests.run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "flashnext-score")) return flashnext_score_tests.run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "flashnext-window-rank")) return flashnext_window_tests.run(gpu, try arg(rest, 0), try std.fmt.parseInt(usize, try arg(rest, 1), 10), try std.fmt.parseInt(u16, try arg(rest, 2), 10), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "flashnext-model-rank")) return flashnext_model_rank_tests.run(gpu, try arg(rest, 0), try std.fmt.parseInt(usize, try arg(rest, 1), 10), try std.fmt.parseInt(u16, try arg(rest, 2), 10), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "flashnext-rank")) return flashnext_rank_tests.run(gpu, try std.fmt.parseInt(usize, try arg(rest, 0), 10), try std.fmt.parseInt(u16, try arg(rest, 1), 10), if (rest.len > 2) rest[2] else "sum");
    if (std.mem.eql(u8, cmd, "flashnext-draft-affine")) return flashnext_draft_affine_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-shared")) return flashnext_shared_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-reduced-slice")) return flashnext_reduced_slice_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-nvfp4-tp")) return flashnext_nvfp4_tp_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-fp8-experts")) return flashnext_fp8_experts_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "moetile")) return @import("moetile_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qmmf-many-contract")) return @import("contract_qmmf_many.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "moetile-contract")) return @import("contract_qmmf_shared.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "moetile-bench")) return @import("moetile_tests.zig").bench(gpu);
    if (std.mem.eql(u8, cmd, "nvfp4-fact")) return nvfp4_fact_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "hy4-nvfp4-experts")) return @import("hy4_nvfp4_experts_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "mla-k16w")) return @import("contract_mla_k16w.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "mla-sink")) return @import("mla_sink_tests.zig").run(gpu, if (rest.len > 0) rest[0] else null);
    if (std.mem.eql(u8, cmd, "hy4-nvfp4-experts-ckpt")) return @import("hy4_nvfp4_experts_tests.zig").runCheckpoint(gpu, try arg(rest, 0), try std.fmt.parseInt(usize, try arg(rest, 1), 10));
    if (std.mem.eql(u8, cmd, "nvfp4-b32")) return nvfp4_b32_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "nvfp4-nz5")) return @import("nvfp4_nz5_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "nvfp4-prefill-contract")) return @import("contract_nvfp4_prefill.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qmmf-sk1-contract")) return @import("contract_qmmf_sk1.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qmmf-prompt")) return @import("qmmf_prompt_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qmmf-prompt-contract")) return @import("contract_qmmf_prompt.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qmmf-prompt-repro")) return @import("qmmf_prompt_tests.zig").repro(gpu);
    if (std.mem.eql(u8, cmd, "qmmf-prompt-bench")) return @import("qmmf_prompt_tests.zig").bench(gpu);
    if (std.mem.eql(u8, cmd, "lane-half")) return lane_half_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "group-proj")) return @import("group_proj_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "prompt16-smallm")) return prompt16_smallm_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "lane-half-n")) return @import("lane_half_n_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-dense-hc")) return flashnext_dense_hc_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-hc")) return flashnext_hc_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-attn")) return flashnext_attn_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-gdn-heads")) {
        if (rest.len > 1) return error.GdnHeadsArguments;
        const heads = @import("flashnext_gdn_heads_tests.zig");
        return if (rest.len == 1) heads.runBaseline(gpu, rest[0]) else heads.run(gpu);
    }
    if (std.mem.eql(u8, cmd, "flashnext-tp-heads")) return @import("flashnext_tp_heads_tests.zig").run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "flashnext-pages")) return @import("contract_fn_pages.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-attn-lanes")) return @import("contract_fn_attn_lanes.zig").run(gpu);
    if (std.mem.startsWith(u8, cmd, "flashnext-readout-")) return if (std.mem.eql(u8, cmd, "flashnext-readout-cut")) @import("flashnext_readout_cut.zig").run(gpu) else if (std.mem.eql(u8, cmd, "flashnext-readout-fused")) @import("flashnext_readout_fused.zig").run(gpu) else error.UnknownCommand;
    if (std.mem.eql(u8, cmd, "info")) return check.info(gpu);
    if (std.mem.eql(u8, cmd, "smoke")) return runtime_tests.smoke(gpu);
    if (std.mem.eql(u8, cmd, "shared-context")) return runtime_tests.sharedContext(gpu);
    if (std.mem.eql(u8, cmd, "graph")) return runtime_tests.graphs(gpu);
    if (std.mem.eql(u8, cmd, "overhead") or std.mem.eql(u8, cmd, "overhead-pdl")) {
        const n = if (rest.len > 0) try std.fmt.parseInt(usize, rest[0], 10) else 1000;
        const reps = if (rest.len > 1) try std.fmt.parseInt(usize, rest[1], 10) else 20;
        return bench.overhead(gpu, n, reps, std.mem.eql(u8, cmd, "overhead-pdl"));
    }
    if (std.mem.eql(u8, cmd, "launch-ex")) return runtime_tests.launchEx(gpu);
    if (std.mem.eql(u8, cmd, "ptx")) return runtime_tests.ptx(gpu);
    if (std.mem.eql(u8, cmd, "symbols")) return runtime_tests.symbols(gpu);
    if (std.mem.eql(u8, cmd, "cublaslt")) return libs_tests.cublaslt(gpu);
    if (std.mem.eql(u8, cmd, "nccl")) return libs_tests.nccl(gpu);
    if (std.mem.eql(u8, cmd, "rank-scatter")) {
        const rank = try std.fmt.parseInt(usize, try arg(rest, 0), 10);
        const world = try std.fmt.parseInt(usize, try arg(rest, 1), 10);
        return rank_scatter_tests.run(gpu, rank, world, if (rest.len > 2) rest[2] else null);
    }
    if (std.mem.eql(u8, cmd, "roce-gather-overlap")) {
        return @import("roce_gather_overlap.zig").run(gpu, try std.fmt.parseInt(usize, try arg(rest, 0), 10), 2);
    }
    if (std.mem.eql(u8, cmd, "roce-gather")) return roce_gather_tests.run(gpu, try std.fmt.parseInt(usize, try arg(rest, 0), 10), if (rest.len > 1) try std.fmt.parseInt(usize, rest[1], 10) else 2);
    if (std.mem.eql(u8, cmd, "rank-sum")) return rank_scatter_tests.sum(gpu);
    if (std.mem.eql(u8, cmd, "nccl-pair")) return libs_tests.ncclPair(gpu, try std.fmt.parseInt(c_int, try arg(rest, 0), 10), try std.fmt.parseInt(c_int, try arg(rest, 1), 10), try arg(rest, 2));
    if (std.mem.eql(u8, cmd, "gdn-replay")) return oracle_tests.gdnReplay(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "gdn-tree")) return oracle_tests.gdnTree(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "triton")) return oracle_tests.tritonKernel(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "fp8-lane")) return fp8_tests.lane(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "fp8-experts")) return fp8_experts_tests.experts(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "nvfp4")) return nvfp4_tests.run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "nvfp4-experts")) return nvfp4_experts_tests.experts(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "mxfp4-experts")) return if (rest.len == 0) @import("mxfp4_experts_tests.zig").experts(gpu) else if (std.mem.eql(u8, rest[0], "contract")) @import("contract_experts_mxfp4.zig").run(gpu) else error.UnknownCommand;
    if (std.mem.eql(u8, cmd, "bf16-experts")) return if (rest.len == 0) @import("bf16_experts_tests.zig").experts(gpu) else if (std.mem.eql(u8, rest[0], "contract")) @import("contract_experts_bf16.zig").run(gpu) else error.UnknownCommand;
    if (std.mem.eql(u8, cmd, "ernie5_5-head")) return @import("contract_ernie5_5_head.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-qmmf")) return @import("contract_ernie5_5_qmmf.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie-qmmf-bench")) return @import("ernie_qmmf_bench.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-index")) return @import("contract_ernie5_5_index.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-mhc")) return @import("contract_ernie5_5_mhc.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-mhc-rows")) return @import("ernie5_5_mhc_rows.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-hca")) return @import("contract_ernie5_5_hca.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-hca-attn")) return @import("contract_ernie5_5_hca_attn.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-vha")) return @import("contract_ernie5_5_vha.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-inv-rope")) return @import("contract_ernie5_5_inv_rope.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-out-gate")) return @import("contract_ernie5_5_out_gate.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-layer-hca")) return @import("ernie5_5_layer_hca.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-hca-rows")) return @import("ernie5_5_hca_rows.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-moe-rows")) return @import("ernie5_5_moe_rows.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-layer-moe")) return @import("ernie5_5_layer_moe.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-layer-dsa")) return @import("ernie5_5_layer_dsa.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-upload")) return @import("ernie5_5_upload.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-model")) return @import("ernie5_5_model.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-decode")) return @import("ernie5_5_decode.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-window")) return @import("ernie5_5_window.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-taps")) return @import("ernie5_5_taps.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-dspark")) return @import("ernie5_5_dspark.zig").run(gpu, if (rest.len > 0) rest[0] else null);
    if (std.mem.eql(u8, cmd, "ernie5_5-drafted")) return @import("ernie5_5_drafted.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-tp")) return @import("ernie5_5_tp.zig").run(gpu, try arg(rest, 0), try std.fmt.parseInt(c_int, try arg(rest, 1), 10), try std.fmt.parseInt(c_int, try arg(rest, 2), 10));
    if (std.mem.eql(u8, cmd, "ernie5_5-l2pf")) return @import("ernie5_5_l2pf.zig").run(gpu, try arg(rest, 0), try std.fmt.parseInt(c_int, try arg(rest, 1), 10), try std.fmt.parseInt(c_int, try arg(rest, 2), 10));
    if (std.mem.eql(u8, cmd, "ernie5_5-batch")) return @import("ernie5_5_batch.zig").run(gpu, try arg(rest, 0), try std.fmt.parseInt(c_int, try arg(rest, 1), 10), try std.fmt.parseInt(c_int, try arg(rest, 2), 10));
    if (std.mem.eql(u8, cmd, "ernie5_5-long")) return @import("ernie5_5_long.zig").run(gpu, try arg(rest, 0), try std.fmt.parseInt(usize, try arg(rest, 1), 10));
    if (std.mem.eql(u8, cmd, "ernie5_5-moe")) return @import("contract_ernie5_5_moe.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-dsp-tap")) return @import("contract_ernie5_5_dsp_tap.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-dsp-pick")) return @import("contract_ernie5_5_dsp_pick.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-dsp-halves")) return @import("contract_ernie5_5_dsp_halves.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-tfq6")) return @import("ernie5_5_tfq6.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "tfq6-a8-staged")) return @import("tfq6_a8_staged_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie-tfq6-a8-tile")) return @import("ernie_tfq6_tile.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "tfq6-rows-contract")) return @import("contract_tfq6_rows.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "tfq6-expert-rows")) return @import("contract_tfq6_expert_rows.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-hca-lists")) return @import("contract_ernie5_5_hca_lists.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ernie5_5-draw")) return @import("contract_ernie5_5_draw.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "gigachat4-norm")) return @import("contract_gigachat4_norm.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "gigachat4-norm-ckpt")) return @import("contract_gigachat4_norm.zig").runCheckpoint(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "ernie5_5-moe-own")) return @import("contract_ernie5_5_moe_own.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "projection-f32")) return projection_f32_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "mxfp8")) return mxfp8_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "quant-ref")) return quant_ref_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "glm-ref")) return glm_ref_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "glm-ref-dsa")) return @import("glm_ref_dsa.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "affine8")) return affine8_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "native-fp")) return native_fp_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "image-nvfp4")) return @import("image_nvfp4_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "affine4-decode")) return affine4_decode_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "absorb-batch")) return absorb_batch_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "wide-rounds")) return wide_rounds_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "w4a8")) return w4a8_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "glm-exl3") or std.mem.eql(u8, cmd, "glm-exl3-items")) return glm_exl3_tests.runCmd(gpu, cmd);
    if (std.mem.eql(u8, cmd, "glm-kda-pad-split")) return glm_kda_pad_check.run(gpu);
    if (std.mem.eql(u8, cmd, "glm-exl3-layer")) return @import("glm_exl3_layer_tests.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "glm-mm-fixed")) return @import("glm_mm_fixed_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "glm-dsa-columns-contract")) return @import("glm_dsa_columns_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "glm-mm-bench")) return @import("glm_mm_bench.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "glm-pdl-order")) return @import("glm_pdl_order.zig").run(gpu, if (rest.len > 0) rest[0] else null);
    if (std.mem.eql(u8, cmd, "glm-index-check")) return glm_index_check.run(gpu);
    if (std.mem.eql(u8, cmd, "glm-index-share-check")) return glm_index_share_check.run(gpu);
    if (std.mem.eql(u8, cmd, "glm-kv-host-slots")) return glm_kv_host_slots.run(gpu);
    if (std.mem.eql(u8, cmd, "glm-vision")) return glm_vision_tests.run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "modelopt")) return modelopt_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "moe")) return moe_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "moe-live")) return @import("moe_live_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "moe-router-bench")) return @import("moe_router_bench.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "experts3")) return experts3_tests.run(gpu, if (rest.len > 0) try std.fmt.parseInt(usize, rest[0], 10) else 0);
    if (std.mem.eql(u8, cmd, "ggml")) return ggml_tests.run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "ggml-bench")) return ggml_tests.bench(gpu);
    if (std.mem.eql(u8, cmd, "checkpoint")) return ck_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "fp8-mma-exact")) return @import("fp8_mma_exact_tests.zig").command(gpu, rest);
    if (std.mem.eql(u8, cmd, "exlr8")) return exlr8_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "exlr8-dense")) return exlr8_dense_tests.run(gpu, if (rest.len > 0) rest[0] else null);
    if (std.mem.eql(u8, cmd, "exlr8-bench")) return exlr8_tests.bench(gpu, try arg(rest, 0), if (rest.len > 1) rest[1] else "home", if (rest.len > 2) try std.fmt.parseInt(u16, rest[2], 10) else 40, if (rest.len > 3) try std.fmt.parseInt(usize, rest[3], 10) else 4);
    if (try @import("exl3_commands.zig").run(gpu, cmd, rest)) return;
    if (std.mem.eql(u8, cmd, "exl3-tp2")) return @import("exl3_tp2_tests.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), if (rest.len > 2) rest[2] else "none");
    if (std.mem.eql(u8, cmd, "qwen35-tp-cut")) return @import("qwen35_tp_cut_tests.zig").run(gpu, try arg(rest, 0), if (rest.len > 1) rest[1] else "1");
    if (std.mem.eql(u8, cmd, "sample")) return sample_tests.draws(gpu);
    if (std.mem.eql(u8, cmd, "nemotron-draws")) return @import("nemotron_draw_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "topk")) return sample_tests.topk(gpu);
    if (std.mem.eql(u8, cmd, "q35-argmax")) return sample_tests.q35Argmax(gpu);
    if (std.mem.eql(u8, cmd, "norms")) return norms_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "norm-rows")) return norm_rows_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "norm-tail")) return norm_tail_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "embed-rows")) return embed_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "tree-round")) return tree_round_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "act-rows")) return act_rows_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "gdn-prep")) return gdn_prep_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "qk-rows")) return qk_rows_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "glue")) return glue_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "lfm2-kernels")) return lfm2_kernel_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "gdn-back")) return gdn_back_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "q4-back")) return q4_back_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "moe-back")) return moe_back_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "attn-back")) return attn_back_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "fn-hc-back")) return fn_hc_back_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "fn-moe-back")) return fn_moe_back_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "fn-pocket")) return fn_pocket_tests.run(gpu, if (rest.len > 0) try std.fmt.parseInt(usize, rest[0], 10) else 0);
    if (std.mem.eql(u8, cmd, "fn-back")) {
        try gdn_back_tests.run(gpu);
        try q4_back_tests.run(gpu);
        try moe_back_tests.run(gpu);
        try fn_moe_back_tests.run(gpu);
        try attn_back_tests.run(gpu);
        try fn_hc_back_tests.run(gpu);
        return;
    }
    if (std.mem.eql(u8, cmd, "pocket"))
        return pocket_tests.run(gpu, if (rest.len > 0) try std.fmt.parseInt(usize, rest[0], 10) else 0);
    if (std.mem.eql(u8, cmd, "lfm2-attention")) return lfm2_attention_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "lfm2-vision")) return lfm2_vision_tests.run(gpu, if (rest.len > 0) rest[0] else null);
    if (std.mem.eql(u8, cmd, "radio")) return radio_tests.run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "radio-processor")) return radio_tests.processor(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2));
    if (std.mem.eql(u8, cmd, "radio-kernels")) return radio_tests.kernels(gpu);
    if (std.mem.eql(u8, cmd, "radio-attention")) return radio_tests.attention(gpu);
    if (std.mem.eql(u8, cmd, "audio-contract")) return @import("contract_nemo_audio.zig").run(gpu) else if (std.mem.eql(u8, cmd, "audio-check")) return @import("audio_check.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), rest.len > 3 and std.mem.eql(u8, rest[3], "layers"));
    if (std.mem.eql(u8, cmd, "window-profile")) return @import("window_profile.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2));
    if (std.mem.eql(u8, cmd, "tree-accept")) return @import("tree_accept.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "chunk-costs")) return @import("chunk_costs.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2));
    if (try request_starts.dispatch(gpu, cmd, rest)) return;
    if (std.mem.eql(u8, cmd, "resume")) return resume_tests.run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.startsWith(u8, cmd, "handover-")) return @import("handover_tests.zig").dispatch(gpu, cmd, rest);
    if (std.mem.eql(u8, cmd, "marks")) return resume_tests.insideChunks(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "prompt-cuts")) return prompt_cuts.run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "prompt-segments")) return prompt_cuts.segments(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "cached-plans-tp2")) return @import("shared_plans.zig").tp2(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "shared-fork")) return shared_fork.run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "recapture")) return recapture_tests.run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "paged")) return paged_tests.run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "grouped-plan")) return grouped_tests.plan(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "grouped-plan-wm")) return grouped_tests.planWm(gpu);
    if (std.mem.eql(u8, cmd, "carveout")) {
        const mib = if (rest.len > 0) try std.fmt.parseInt(usize, rest[0], 10) else cuda.carveout.default_bytes >> 20;
        return carveout_tests.run(gpu, if (rest.len > 1) rest[1] else cuda.carveout.default_card, mib);
    }
    if (std.mem.eql(u8, cmd, "q27-back")) return @import("q27_back_tests.zig").run(gpu, .all);
    if (std.mem.eql(u8, cmd, "q27-gemm")) return @import("q27_gemm_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "gdn-back-27b")) return gdn_back_tests.runShape(gpu, 5120, 64);
    if (std.mem.eql(u8, cmd, "tfq3-contract")) return @import("tfq3_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "tfq5-contract")) return @import("tfq5_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "tfq5-bench")) return @import("tfq5_tests.zig").bench(gpu);
    if (std.mem.eql(u8, cmd, "tfq5-rows-contract")) return @import("contract_tfq5.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "nanbeige43-window-parity")) return @import("nanbeige43.zig").parity(gpu, rest);
    if (std.mem.eql(u8, cmd, "nanbeige43-ttft")) return @import("nanbeige43.zig").ttft(gpu, rest);
    if (std.mem.eql(u8, cmd, "nanbeige43-greedy")) return @import("nanbeige43.zig").greedy(gpu, rest);
    if (std.mem.eql(u8, cmd, "nanbeige43-cache")) return @import("nanbeige43.zig").cache(gpu, rest);
    if (std.mem.eql(u8, cmd, "nanbeige43-oracle")) return @import("nanbeige43.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "nanbeige43-plant")) return @import("nanbeige43_plant.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "nanbeige43-decode")) return @import("nanbeige43_decode.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "nanbeige43-dflash2")) return @import("nanbeige43_dflash2.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "gqa6-prompt-serial")) return @import("contract_paged_attn.zig").comparePromptSerial(gpu);
    if (std.mem.eql(u8, cmd, "gqa6-prompt-pair")) return @import("contract_paged_pair.zig").compare(gpu);
    if (std.mem.eql(u8, cmd, "kernel-contract")) return contract_tests.run(gpu, rest);
    if (std.mem.eql(u8, cmd, "glm-loop-mla")) return @import("glm_loop_mla_device.zig").runAll(gpu);
    if (std.mem.eql(u8, cmd, "nemochonk-vision-contract")) return @import("contract_nemochonk_vision.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "muse-glimmer-exl3-seam")) return @import("contract_muse_glimmer_attn.zig").seamCheck(gpu);
    if (std.mem.eql(u8, cmd, "gb10-grouped-contract")) return @import("contract_gb10_many.zig").runAll(gpu);
    if (std.mem.eql(u8, cmd, "qmm-prefill-many-contract")) return qmm_prefill_many_contract.run(gpu);
    if (std.mem.eql(u8, cmd, "qmm-prefill-tile22-contract")) return @import("contract_qmm_prefill_tile22.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qmm-prefill-stages2-contract")) return @import("contract_qmm_prefill_stages2.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "cuda-prompt-gemm-profile")) {
        if (rest.len < 1 or rest.len > 2) return error.PromptGemmProfileArguments;
        return @import("qwen_prompt_gemm_profile.zig").run(gpu, rest[0], if (rest.len == 2) rest[1] else null);
    }
    if (std.mem.eql(u8, cmd, "qmm-prefill-many-bench")) return qmm_prefill_many_contract.bench(gpu);
    if (std.mem.eql(u8, cmd, "prompt-swiglu-contract")) return @import("contract_prompt_swiglu.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "thor-nvfp4-unpack-contract")) return @import("contract_nvfp4_thor.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "thor-union-contract")) return @import("contract_thor_union.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "thor-vl1-mask-contract")) return @import("contract_thor_vl1_mask.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "thor-w4a16-contract")) return @import("contract_thor_w4a16.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "prompt-swiglu-bench")) return @import("contract_prompt_swiglu.zig").bench(gpu);
    if (std.mem.eql(u8, cmd, "int4-contract")) return @import("contract_int4_run.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "fitq-contract")) return @import("contract_fitq_run.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "mtp-rows")) return @import("contract_qwen_mtp_rows.zig").alone(gpu);
    if (std.mem.eql(u8, cmd, "qwen-pages")) return @import("contract_qwen_pages.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-mt2-paged")) return @import("contract_qwen_mt2_paged.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-prompt-split")) return @import("contract_qwen_prompt_split.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-prompt-coop")) return @import("contract_qwen_prompt_coop.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-merge-wide")) return @import("contract_qwen_merge_wide.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-shared-prefix")) return @import("contract_qwen_shared_prefix.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "qwen-norm-shift")) return @import("qwen_norm_shift_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-prefill-cap")) return @import("qwen_prefill_cap_tests.zig").run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "clef")) return @import("clef_tests.zig").run(gpu, rest);
    if (std.mem.startsWith(u8, cmd, "dots-")) return @import("dots_tests.zig").run(gpu, cmd, rest);
    if (std.mem.eql(u8, cmd, "qwen-pending")) return @import("contract_qwen_pending.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "qwen-table")) return @import("contract_qwen_table.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "dspine-table")) return @import("dspine_table_tests.zig").runAll(gpu);
    if (std.mem.eql(u8, cmd, "minimax-contract")) return @import("contract_minimax.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ricursive-dflash2-attn-contract")) return @import("contract_ricursive_dflash2_attn.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ricursive-dflash2-contract")) return @import("contract_ricursive_dflash2.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ripple-drafted")) return @import("ripple_drafted_tests.zig").run(gpu);
    if (try ripple.run(gpu, cmd)) return;
    if (std.mem.eql(u8, cmd, "qwen-pdl-stress")) return @import("contract_qwen_pdl.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "rope-yarn")) return @import("contract_qwen_rope_yarn.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "kernel-contract-limits")) return @import("contract_limits.zig").fatbins(
        gpu,
        try arg(rest, 0),
        if (rest.len > 1) rest[1] else null,
        if (rest.len > 2) rest[2] else null,
    );
    if (std.mem.eql(u8, cmd, "pocket-contract")) return @import("contract_pocket.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "flashnext-modelopt-contract")) return @import("contract_flashnext_modelopt.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "drama3-fp8-contract")) return @import("contract_drama3_fp8.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "moss-contract")) return @import("contract_moss_image.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "idol-decoder-contract")) return @import("contract_idol_decoder.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ricursive-tp2-contract")) return @import("contract_ricursive_tp2.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "ricursive-tp2-draft-contract")) return @import("contract_ricursive_tp2_draft.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "nemochonk-tp-contract")) return @import("contract_nemochonk_tp.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "nemochonk-dsa-topk-contract")) return @import("contract_nemochonk_dsa_topk.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "idol-contract")) return @import("contract_idol.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "uocr-contract")) return @import("contract_uocr.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "uocr-decode")) return @import("uocr_decode.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "tree")) return tree_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "block")) return block_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "window")) return window_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "window-rows")) return window_rows_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "window-pages-512")) return window_pages512_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "window-bench")) return window_bench.run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "moe-glue")) return moe_glue_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "dense-rows")) return dense_rows_tests.run(gpu);
    if (std.mem.eql(u8, cmd, "train-pack")) return train_pack.run(gpu, try arg(rest, 0), try arg(rest, 1), if (rest.len > 2) try std.fmt.parseInt(usize, rest[2], 10) else 24);
    if (std.mem.eql(u8, cmd, "glm-lanes-cover")) return glm_lanes_tests.coverCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "glm-graph-check")) return @import("glm_graph_tests.zig").graphCheck(gpu, try arg(rest, 0), try std.fmt.parseInt(c_int, try arg(rest, 1), 10), try std.fmt.parseInt(c_int, try arg(rest, 2), 10));
    if (std.mem.eql(u8, cmd, "glm-paged-check")) return glm_paged_tests.pagedCheck(gpu, try arg(rest, 0), try std.fmt.parseInt(c_int, try arg(rest, 1), 10), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "glm-shared-starts-check")) return @import("glm_shared_starts_tests.zig").sharedCheck(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "glm-shared-check")) return glm_lanes_tests.sharedCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "glm-pair-check")) return glm_pair_tests.pairCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "glm-split-check")) return glm_split_tests.splitCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "glm-cap-check")) return glm_cap_tests.capCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "glm-solo-check")) return glm_solo_tests.soloCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "glm-keep-seqs-check")) return glm_keep_seqs_tests.keepSeqsCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10));
    if (std.mem.eql(u8, cmd, "glm-multifill-check")) return glm_multifill_check.multifillCheck(gpu, try arg(rest, 0), try std.fmt.parseInt(c_int, try arg(rest, 1), 10), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try arg(rest, 3), if (rest.len > 4) rest[4] else null);
    if (std.mem.eql(u8, cmd, "glm-tap-split-check")) return glm_tap_tests.tapSplitCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    if (std.mem.eql(u8, cmd, "glm-mtp-shared-check")) return @import("glm_mtp_shared_tests.zig").run(gpu, try arg(rest, 0), if (rest.len > 1) try std.fmt.parseInt(c_int, rest[1], 10) else 0, if (rest.len > 2) try std.fmt.parseInt(c_int, rest[2], 10) else 1, if (rest.len > 3) rest[3] else null);
    if (std.mem.eql(u8, cmd, "glm-twin-check")) return @import("glm_twin_tests.zig").run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "glm-tfq6-width")) return @import("glm_tfq6_tests.zig").widthCheck(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "glm-synth")) {
        const kind = if (rest.len > 1) std.meta.stringToEnum(glm_synth.Kind, rest[1]) orelse return error.UnknownCommand else .nvfp4;
        return glm_synth.run(gpu, try arg(rest, 0), kind);
    }
    if (std.mem.eql(u8, cmd, "glm-loader-gate")) return glm_loader_gate.run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "glm-fp8g-shares")) return glm_fp8g_shares.run(gpu);
    if (std.mem.startsWith(u8, cmd, "dory-")) return @import("dory_serve_tests.zig").run(gpu, cmd, rest);
    if (std.mem.eql(u8, cmd, "gemma4-states")) return @import("gemma4_states_tests.zig").states(gpu, rest);
    if (std.mem.eql(u8, cmd, "spark25-pages")) return @import("spark25_pages_tests.zig").pages(gpu, rest);
    if (std.mem.eql(u8, cmd, "gemma4-pages")) return @import("gemma4_pages_tests.zig").pages(gpu, rest);
    if (std.mem.eql(u8, cmd, "gemma4-ple")) return @import("gemma4_ple_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "gemma4-e4b-force")) return @import("gemma4_e4b_force.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "dory")) return dory_tests.greedy(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "kolibri-fixture")) return @import("kolibri_fixture.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), if (rest.len > 2) rest[2] else "");
    if (std.mem.eql(u8, cmd, "kolibri-layer")) return @import("kolibri_fixture.zig").layer(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3), if (rest.len > 4) rest[4] else "");
    if (std.mem.eql(u8, cmd, "kolibri-reference")) return kolibri_layer_tests.reference(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "kolibri-layers")) return kolibri_layer_tests.layers(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "kolibri11-fp4-cache")) return @import("kolibri11_fp4_tests.zig").cache(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "kolibri11-selection")) return kolibri11_sparse.selection(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "kolibri11-paths")) return kolibri11_sparse.paths(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "kolibri11-run")) return kolibri11_sparse.run(gpu, rest);
    if (std.mem.eql(u8, cmd, "kolibri11-diverge")) return kolibri11_sparse.diverge(gpu, rest);
    if (std.mem.eql(u8, cmd, "kolibri11-picks")) return kolibri11_sparse.picks(gpu, rest);
    if (std.mem.eql(u8, cmd, "kolibri11-forced")) return kolibri11_sparse.forced(gpu, rest);
    if (std.mem.eql(u8, cmd, "nvfp4-round")) return @import("nvfp4_round_tests.zig").run(gpu);
    if (std.mem.eql(u8, cmd, "kolibri11-long")) return @import("kolibri11_long.zig").run(gpu, rest);
    if (std.mem.eql(u8, cmd, "kolibri-full")) return kolibri_tests.full(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2));
    if (std.mem.eql(u8, cmd, "kolibri-drafter-resume")) return @import("kolibri_drafter_tests.zig").resumed(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "kolibri-audit-counts")) return @import("kolibri_audit.zig").counts(gpu, rest);
    if (std.mem.eql(u8, cmd, "kolibri-audit-taps")) return @import("kolibri_audit.zig").taps(gpu, rest);
    if (std.mem.eql(u8, cmd, "kolibri11-attn-ref")) return @import("kolibri11_attn_ref.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2));
    if (std.mem.eql(u8, cmd, "kolibri11-tile-bench")) return @import("kolibri11_tile_bench.zig").run(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2));
    if (std.mem.eql(u8, cmd, "inkling2-unpack-exhaustive")) return @import("inkling2_unpack_tests.zig").run(gpu, if (rest.len > 0) rest[0] else null);
    if (std.mem.eql(u8, cmd, "inkling2-serving")) return @import("inkling2_serving_tests.zig").run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "inkling2-dflash2-absorb")) return @import("inkling2_dflash2_absorb_tests.zig").run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "inkling2-dspark-serving")) return @import("inkling2_dspark_serving.zig").run(gpu, try arg(rest, 0), try arg(rest, 1));
    if (std.mem.eql(u8, cmd, "kolibri-pages")) return @import("kolibri_pages_tests.zig").pages(gpu, rest);
    if (std.mem.eql(u8, cmd, "kolibri-greedy")) return kolibri_tests.greedy(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), try arg(rest, 3));
    if (std.mem.eql(u8, cmd, "kolibri-logits")) return kolibri_tests.logits(gpu, try arg(rest, 0), try arg(rest, 1), try arg(rest, 2), if (rest.len > 3) rest[3] else null);
    if (std.mem.eql(u8, cmd, "aot-fallback")) return aot_fallback_tests.run(gpu, try arg(rest, 0));
    if (std.mem.eql(u8, cmd, "glm-lanes-concurrent")) return glm_lanes_tests.concurrentCheck(gpu, try arg(rest, 0), try arg(rest, 1), try std.fmt.parseInt(c_int, try arg(rest, 2), 10), try std.fmt.parseInt(c_int, try arg(rest, 3), 10), try arg(rest, 4));
    std.debug.print("{s}", .{usage});
    return error.UnknownCommand;
}
fn hasFlag(flags: []const [:0]const u8, name: []const u8) bool {
    for (flags) |f| if (std.mem.eql(u8, f, name)) return true;
    return false;
}
