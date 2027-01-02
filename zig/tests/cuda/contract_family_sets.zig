//! The CUDA contract's family sets, Clef's joint schema head, ZONOS3's kernels, TFQ3 MMA MoE, and Ling.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const g = @import("core").contract.gates;

const Prompt = @import("contract_qmmf_prompt.zig").Registrations;
const Many = @import("contract_qmmf_many.zig").Registrations;
const SharedDown = @import("contract_qmmf_shared.zig").Registrations;
const Grouped = @import("contract_gb10_many.zig").Registrations;

pub const Sets = struct {
    gpa: std.mem.Allocator,
    bf16_experts: *@import("contract_experts_bf16.zig").Set,
    nvfp4_round: *@import("contract_nvfp4_round.zig").Set,
    mxfp4_experts: *@import("contract_experts_mxfp4.zig").Set,
    ernie5_5_head: *@import("contract_ernie5_5_head.zig").Set,
    ernie5_5_index: *@import("contract_ernie5_5_index.zig").Set,
    ernie5_5_mhc: *@import("contract_ernie5_5_mhc.zig").Set,
    ernie5_5_hca: *@import("contract_ernie5_5_hca.zig").Set,
    ernie5_5_hca_attn: *@import("contract_ernie5_5_hca_attn.zig").Set,
    ernie5_5_vha: *@import("contract_ernie5_5_vha.zig").Set,
    ernie5_5_vha_gathered: *@import("contract_ernie5_5_vha_gathered.zig").Set,
    ernie5_5_inv_rope: *@import("contract_ernie5_5_inv_rope.zig").Set,
    ernie5_5_out_gate: *@import("contract_ernie5_5_out_gate.zig").Set,
    ernie5_5_moe: *@import("contract_ernie5_5_moe.zig").Set,
    ernie5_5_dsp_tap: *@import("contract_ernie5_5_dsp_tap.zig").Set,
    ernie5_5_dsp_pick: *@import("contract_ernie5_5_dsp_pick.zig").Set,
    ernie5_5_dsp_halves: *@import("contract_ernie5_5_dsp_halves.zig").Set,
    ernie5_5_hca_lists: *@import("contract_ernie5_5_hca_lists.zig").Set,
    ernie5_5_draw: *@import("contract_ernie5_5_draw.zig").Set,
    gigachat4_norm: *@import("contract_gigachat4_norm.zig").Set,
    nemotron_decision: *@import("contract_nemotron_decision.zig").Set,
    ernie5_5_moe_own: *@import("contract_ernie5_5_moe_own.zig").Set,
    pocket: *@import("contract_pocket.zig").Set,
    minimax: *@import("contract_minimax.zig").Set,
    inkling2: *@import("contract_inkling2.zig").Set,
    moss: *@import("contract_moss_image.zig").Set,
    nemo_audio: *@import("contract_nemo_audio.zig").Set,
    qwen3_asr: *@import("contract_qwen3_asr.zig").Set,
    glm_vision: *@import("contract_glm_vision.zig").Set,
    modelopt: *@import("contract_flashnext_modelopt.zig").Set,
    grouped: *Grouped,
    flashnext: *@import("contract_flashnext_more.zig").Set,
    flashnext_dflash2: *@import("contract_flashnext_dflash2.zig").Set,
    flashnext_dflash2_batch: *@import("contract_flashnext_dflash2_batch.zig").Set,
    flashnext_scale_idx: *@import("contract_flashnext_scale_index.zig").Set,
    exl3: *@import("contract_exl3.zig").Set,
    tfq5: *@import("contract_tfq5.zig").Set,
    shared_down: *SharedDown,
    many: *Many,
    ernie_bulk: ?*@import("contract_ernie5_5_qmmf.zig").Set,
    prompt: *Prompt,
    muse: *@import("contract_muse.zig").Group,
    a: std.mem.Allocator,
    joint_schema: *@import("contract_joint_schema.zig").Set,
    clef: ?*@import("contract_clef.zig").Set,
    dsv41_top_positions: ?*@import("contract_dsv41_top_positions.zig").Set,
    nc_vision: ?*@import("contract_nemochonk_vision.zig").Set,
    repetition: *@import("contract_repetition_set.zig").Set,
    idol: *@import("contract_idol.zig").Set,
    idol_decoder: *@import("contract_idol_decoder.zig").Set,
    glm_moe: *@import("contract_glm_moe_direct.zig").Set,
    zonos3: *@import("contract_zonos3.zig").Set,
    hy4_ihc_hc: *@import("contract_hy4_hc.zig").Set,
    topk_rows: *@import("contract_topk_rows.zig").Set,
    sparse_index: *@import("contract_sparse_index.zig").Set,
    sparse_index_r8: *@import("contract_sparse_index_r8.zig").Set,
    sparse_attn: *@import("contract_sparse_attn.zig").Set,
    hy4_route_rows: *@import("contract_hy4_route_rows.zig").Set,
    hy4_engram_fp8: *@import("contract_hy4_engram_fp8.zig").Set,
    hy4_mla_paged: *@import("contract_hy4_mla_paged.zig").Set,
    hy4_index_paged: *@import("contract_hy4_index_paged.zig").Set,
    ripple: *@import("contract_ricursive_tp2.zig").Set,
    ripple_draft: *@import("contract_ricursive_tp2_draft.zig").Set,
    sparse_rows: *@import("contract_sparse_rows.zig").Set,
    tfq3_mma: *@import("contract_tfq3_mma.zig").Set,
    tfq5_grouped: *@import("contract_tfq5_grouped.zig").Set,
    tfq5_mma: *@import("contract_tfq5_mma.zig").Set,
    tfq5_shared: *@import("contract_tfq5_moe_shared.zig").Set,
    tfq6_a8: *@import("contract_tfq6_a8.zig").Set,
    sparse_pool: *@import("contract_sparse_pool.zig").Set,
    release: *@import("contract_release.zig").Set,
    release_ex: *@import("contract_release_ex_set.zig").Set,
    qsa_cl: *@import("contract_qsa_select_cl.zig").Set,
    fitq: *@import("contract_fitq_run.zig").Set,
    qmmf_quarter: *@import("contract_qmmf_quarter.zig").Set,
    exl3_mul1_k8: *@import("contract_exl3_mul1_k8.zig").Set,
    exl3_mul1_rot: *@import("contract_exl3_mul1_rot.zig").Set,
    exl3_mul1_prompt: *@import("contract_exl3_mul1_prompt.zig").Set,
    fitq2: *@import("contract_fitq2.zig").Set,
    ling: *@import("contract_ling.zig").Set,
    vonly: *@import("contract_window_vonly.zig").Set,
    nemochonk_exl3: *@import("contract_nemochonk_exl3.zig").Set,
    nemochonk_fq2: *@import("contract_nemochonk_fq2.zig").Set,
    nemochonk_tp: *@import("contract_nemochonk_tp.zig").Set,
    nemochonk_dsa_topk: *@import("contract_nemochonk_dsa_topk.zig").Set,
    nemochonk_head_screen: *@import("contract_nemochonk_head_screen.zig").Set,
    muse_glimmer: *@import("contract_muse_glimmer_attn.zig").Set,
    sioq_v098: *@import("contract_sioq_v098.zig").Set,
    tfq3_grouped: *@import("contract_tfq3_grouped.zig").Set,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, controls: cuda.Module, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel), affine4: *cuda.qlinear.Affine4Kernels, cap: u32) !Sets {
        const bf16_experts = try @import("contract_experts_bf16.zig").Set.init(gpu, s, a, list);
        errdefer bf16_experts.deinit();
        const flashnext_scale_idx = try @import("contract_flashnext_scale_index.zig").Set.init(gpu, s, a, list);
        errdefer flashnext_scale_idx.deinit();
        const nvfp4_round = try @import("contract_nvfp4_round.zig").Set.init(gpu, s, a, list);
        errdefer nvfp4_round.deinit();
        const mxfp4_experts = try @import("contract_experts_mxfp4.zig").Set.init(gpu, s, a, list);
        errdefer mxfp4_experts.deinit();
        const ernie5_5_head = try @import("contract_ernie5_5_head.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_head.deinit();
        const ernie5_5_index = try @import("contract_ernie5_5_index.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_index.deinit();
        const ernie5_5_mhc = try @import("contract_ernie5_5_mhc.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_mhc.deinit();
        const ernie5_5_hca = try @import("contract_ernie5_5_hca.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_hca.deinit();
        const ernie5_5_hca_attn = try @import("contract_ernie5_5_hca_attn.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_hca_attn.deinit();
        const ernie5_5_vha = try @import("contract_ernie5_5_vha.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_vha.deinit();
        const ernie5_5_vha_gathered = try @import("contract_ernie5_5_vha_gathered.zig").Set.init(gpu, s, a, list, &ernie5_5_vha.hca);
        errdefer ernie5_5_vha_gathered.deinit();
        const ernie5_5_inv_rope = try @import("contract_ernie5_5_inv_rope.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_inv_rope.deinit();
        const ernie5_5_out_gate = try @import("contract_ernie5_5_out_gate.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_out_gate.deinit();
        const ernie5_5_moe = try @import("contract_ernie5_5_moe.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_moe.deinit();
        const ernie5_5_dsp_tap = try @import("contract_ernie5_5_dsp_tap.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_dsp_tap.deinit();
        const ernie5_5_dsp_pick = try @import("contract_ernie5_5_dsp_pick.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_dsp_pick.deinit();
        const ernie5_5_dsp_halves = try @import("contract_ernie5_5_dsp_halves.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_dsp_halves.deinit();
        const ernie5_5_hca_lists = try @import("contract_ernie5_5_hca_lists.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_hca_lists.deinit();
        const ernie5_5_draw = try @import("contract_ernie5_5_draw.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_draw.deinit();
        const gigachat4_norm = try @import("contract_gigachat4_norm.zig").Set.init(gpu, s, a, list);
        errdefer gigachat4_norm.deinit();
        const nemotron_decision = try @import("contract_nemotron_decision.zig").Set.init(gpu, s, a, list);
        errdefer nemotron_decision.deinit();
        const ernie5_5_moe_own = try @import("contract_ernie5_5_moe_own.zig").Set.init(gpu, s, a, list);
        errdefer ernie5_5_moe_own.deinit();
        const pocket = try @import("contract_pocket.zig").Set.init(gpu, s, a, list);
        errdefer pocket.deinit();
        const minimax = try @import("contract_minimax.zig").Set.init(gpu, s, a, list);
        errdefer minimax.deinit();
        const inkling2 = try @import("contract_inkling2.zig").Set.init(gpu, s, a, list, controls);
        errdefer inkling2.deinit();
        const moss = try @import("contract_moss_image.zig").Set.init(gpu, s, a, list);
        errdefer moss.deinit();
        const nemo_audio = try @import("contract_nemo_audio.zig").Set.init(gpu, s, a, list);
        errdefer nemo_audio.deinit();
        const qwen3_asr = try @import("contract_qwen3_asr.zig").Set.init(gpu, s, a, list);
        errdefer qwen3_asr.deinit();
        const glm_vision = try @import("contract_glm_vision.zig").Set.init(gpu, s, a, list);
        errdefer glm_vision.deinit();
        const modelopt = try @import("contract_flashnext_modelopt.zig").Set.init(gpu, s, a, list);
        errdefer modelopt.deinit();
        const grouped = try gpu.gpa.create(Grouped);
        errdefer gpu.gpa.destroy(grouped);
        grouped.* = Grouped.init(gpu, s, affine4);
        errdefer grouped.deinit();
        try grouped.append(cap, a, list);
        const flashnext = try @import("contract_flashnext_more.zig").Set.init(gpu, s, a, list, controls);
        errdefer flashnext.deinit();
        const flashnext_dflash2 = try @import("contract_flashnext_dflash2.zig").Set.init(gpu, s, controls, a, list);
        errdefer flashnext_dflash2.deinit();
        const flashnext_dflash2_batch = try @import("contract_flashnext_dflash2_batch.zig").Set.init(gpu, s, a, list);
        errdefer flashnext_dflash2_batch.deinit();
        const exl3 = try gpu.gpa.create(@import("contract_exl3.zig").Set);
        exl3.* = .{};
        errdefer {
            exl3.deinit();
            gpu.gpa.destroy(exl3);
        }
        try exl3.add(gpu, s, list);
        const tfq5 = try @import("contract_tfq5.zig").Set.init(gpu, s, a, list);
        errdefer tfq5.deinit();
        const many = try gpu.gpa.create(Many);
        errdefer gpu.gpa.destroy(many);
        many.* = .{ .gpu = gpu, .lane = &modelopt.lane, .stream = s };
        errdefer many.deinit();
        try many.append(list);
        const shared_down = try SharedDown.create(gpu, s, &modelopt.lane, a, list);
        errdefer shared_down.deinit();
        const ernie_bulk = try @import("contract_ernie5_5_qmmf.zig").Set.init(gpu, s, &modelopt.lane, a, list);
        errdefer if (ernie_bulk) |set| set.deinit();
        const prompt = try gpu.gpa.create(Prompt);
        errdefer gpu.gpa.destroy(prompt);
        var prompt_lane = modelopt.lane; // the tile in this set's copy only, as Flash Next loads it
        try prompt_lane.loadPrompt(gpu.d);
        prompt.* = Prompt.init(gpu, s, prompt_lane);
        errdefer prompt.deinit();
        try prompt.append(cap, a, list);
        const muse = try @import("contract_muse.zig").Group.create(a, gpu, s, list);
        errdefer muse.destroy(a);
        const repetition = try @import("contract_repetition_set.zig").Set.create(gpu, s, controls, a, list);
        errdefer repetition.deinit();
        const joint_schema = try @import("contract_joint_schema.zig").Set.init(gpu, s, a, list);
        errdefer joint_schema.deinit();
        const clef = if (cap == 121) try @import("contract_clef.zig").Set.init(gpu, s, a, list) else null;
        errdefer if (clef) |set| set.deinit();
        const dsv41_top_positions = if (cap >= 90) try @import("contract_dsv41_top_positions.zig").Set.init(gpu, s, a, list) else null;
        errdefer if (dsv41_top_positions) |set| set.deinit();
        const nc_vision = if (cap == 121) try @import("contract_nemochonk_vision.zig").Set.init(gpu, s, controls, a, list) else null;
        errdefer if (nc_vision) |set| set.deinit();
        const idol = try @import("contract_idol.zig").Set.init(gpu, s, a, list);
        errdefer idol.deinit();
        const idol_decoder = try @import("contract_idol_decoder.zig").Set.init(gpu, s, a, list);
        errdefer idol_decoder.deinit();
        const glm_moe = try @import("contract_glm_moe_direct.zig").Set.init(gpu, s, a, list);
        const zonos3, const hy4_ihc_hc = try initPair(
            @import("contract_zonos3.zig").Set,
            @import("contract_hy4_hc.zig").Set,
            gpu,
            s,
            a,
            list,
        );
        errdefer hy4_ihc_hc.deinit();
        errdefer zonos3.deinit();
        const hy4_engram_fp8 = try @import("contract_hy4_engram_fp8.zig").Set.init(gpu, s, a, list);
        errdefer hy4_engram_fp8.deinit();
        const topk_rows, const sparse_index = try @import("contract_set_pair.zig").pair(@import("contract_topk_rows.zig").Set, @import("contract_sparse_index.zig").Set, .{ gpu, s, a, list });
        errdefer topk_rows.deinit();
        errdefer sparse_index.deinit();
        const sparse_index_r8 = try @import("contract_sparse_index_r8.zig").Set.init(gpu, s, a, list);
        errdefer sparse_index_r8.deinit();
        const sparse_attn, const hy4_route_rows = try initPair(
            @import("contract_sparse_attn.zig").Set,
            @import("contract_hy4_route_rows.zig").Set,
            gpu,
            s,
            a,
            list,
        );
        errdefer sparse_attn.deinit();
        errdefer hy4_route_rows.deinit();
        const hy4_mla_paged = try @import("contract_hy4_mla_paged.zig").Set.init(gpu, s, a, list);
        errdefer hy4_mla_paged.deinit();
        const hy4_index_paged = try @import("contract_hy4_index_paged.zig").Set.init(gpu, s, a, list);
        errdefer hy4_index_paged.deinit();
        const ripple = try @import("contract_ricursive_tp2.zig").Set.init(gpu, s, a, list);
        errdefer ripple.deinit();
        const ripple_draft = try @import("contract_ricursive_tp2_draft.zig").Set.init(gpu, s, a, list);
        errdefer ripple_draft.deinit();
        const sparse_rows = try @import("contract_sparse_rows.zig").Set.init(gpu, s, a, list);
        errdefer sparse_rows.deinit();
        const tfq3_mma = try @import("contract_tfq3_mma.zig").Set.init(gpu, s, a, list);
        errdefer tfq3_mma.deinit();
        const tfq5_grouped = try @import("contract_tfq5_grouped.zig").Set.init(gpu, s, a, list);
        errdefer tfq5_grouped.deinit();
        const tfq5_mma = try @import("contract_tfq5_mma.zig").Set.init(gpu, s, a, list);
        errdefer tfq5_mma.deinit();
        const tfq5_shared = try @import("contract_tfq5_moe_shared.zig").Set.init(gpu, s, a, list);
        errdefer tfq5_shared.deinit();
        const tfq6_a8 = try @import("contract_tfq6_a8.zig").Set.init(gpu, s, a, list);
        errdefer tfq6_a8.deinit();
        const sparse_pool = try @import("contract_sparse_pool.zig").Set.init(gpu, s, a, list);
        errdefer sparse_pool.deinit();
        const release = try @import("contract_release.zig").Set.init(gpu, s, a, list);
        errdefer release.deinit();
        const release_ex = try @import("contract_release_ex_set.zig").Set.init(gpu, s, a, list);
        errdefer release_ex.deinit();
        const qsa_cl = try @import("contract_qsa_select_cl.zig").Set.init(gpu, s, a, list);
        errdefer qsa_cl.deinit();
        const fitq, const qmmf_quarter = try initPair(
            @import("contract_fitq_run.zig").Set,
            @import("contract_qmmf_quarter.zig").Set,
            gpu,
            s,
            a,
            list,
        );
        errdefer qmmf_quarter.deinit();
        errdefer fitq.deinit();
        const exl3_mul1_k8, const exl3_mul1_rot = try initPair(
            @import("contract_exl3_mul1_k8.zig").Set,
            @import("contract_exl3_mul1_rot.zig").Set,
            gpu,
            s,
            a,
            list,
        );
        errdefer exl3_mul1_rot.deinit();
        errdefer exl3_mul1_k8.deinit();
        const exl3_mul1_prompt = try @import("contract_exl3_mul1_prompt.zig").Set.init(gpu, s, a, list);
        errdefer exl3_mul1_prompt.deinit();
        const fitq2 = try @import("contract_fitq2.zig").Set.init(gpu, s, a, list);
        errdefer fitq2.deinit();
        const ling, const vonly = try initPair(
            @import("contract_ling.zig").Set,
            @import("contract_window_vonly.zig").Set,
            gpu,
            s,
            a,
            list,
        );
        errdefer vonly.deinit();
        errdefer ling.deinit();
        const nemochonk_exl3 = try @import("contract_nemochonk_exl3.zig").Set.init(gpu, s, a, list);
        errdefer nemochonk_exl3.deinit();
        const nemochonk_fq2 = try @import("contract_nemochonk_fq2.zig").Set.init(gpu, s, a, list);
        errdefer nemochonk_fq2.deinit();
        const nemochonk_tp = try @import("contract_nemochonk_tp.zig").Set.init(gpu, s, controls, a, list);
        errdefer nemochonk_tp.deinit();
        const nemochonk_dsa_topk = try @import("contract_nemochonk_dsa_topk.zig").Set.init(gpu, s, controls, a, list);
        errdefer nemochonk_dsa_topk.deinit();
        const nemochonk_head_screen = try @import("contract_nemochonk_head_screen.zig").Set.init(gpu, s, a, list);
        errdefer nemochonk_head_screen.deinit();
        const muse_glimmer = try @import("contract_muse_glimmer_attn.zig").Set.init(gpu, s, controls, a, list);
        errdefer muse_glimmer.deinit();
        const sioq_v098 = try @import("contract_sioq_v098.zig").Set.init(gpu, s, a, list);
        errdefer sioq_v098.deinit();
        const tfq3_grouped = try @import("contract_tfq3_grouped.zig").Set.init(gpu, s, a, list);
        errdefer tfq3_grouped.deinit();
        return .{
            .gpa = gpu.gpa,
            .bf16_experts = bf16_experts,
            .nvfp4_round = nvfp4_round,
            .mxfp4_experts = mxfp4_experts,
            .ernie5_5_head = ernie5_5_head,
            .ernie5_5_index = ernie5_5_index,
            .ernie5_5_mhc = ernie5_5_mhc,
            .ernie5_5_hca = ernie5_5_hca,
            .ernie5_5_hca_attn = ernie5_5_hca_attn,
            .ernie5_5_vha = ernie5_5_vha,
            .ernie5_5_vha_gathered = ernie5_5_vha_gathered,
            .ernie5_5_inv_rope = ernie5_5_inv_rope,
            .ernie5_5_out_gate = ernie5_5_out_gate,
            .ernie5_5_moe = ernie5_5_moe,
            .ernie5_5_dsp_tap = ernie5_5_dsp_tap,
            .ernie5_5_dsp_pick = ernie5_5_dsp_pick,
            .ernie5_5_dsp_halves = ernie5_5_dsp_halves,
            .ernie5_5_hca_lists = ernie5_5_hca_lists,
            .ernie5_5_draw = ernie5_5_draw,
            .gigachat4_norm = gigachat4_norm,
            .nemotron_decision = nemotron_decision,
            .ernie5_5_moe_own = ernie5_5_moe_own,
            .pocket = pocket,
            .minimax = minimax,
            .inkling2 = inkling2,
            .moss = moss,
            .nemo_audio = nemo_audio,
            .qwen3_asr = qwen3_asr,
            .glm_vision = glm_vision,
            .modelopt = modelopt,
            .grouped = grouped,
            .flashnext = flashnext,
            .flashnext_dflash2 = flashnext_dflash2,
            .flashnext_dflash2_batch = flashnext_dflash2_batch,
            .exl3 = exl3,
            .tfq5 = tfq5,
            .shared_down = shared_down,
            .many = many,
            .ernie_bulk = ernie_bulk,
            .prompt = prompt,
            .joint_schema = joint_schema,
            .clef = clef,
            .dsv41_top_positions = dsv41_top_positions,
            .nc_vision = nc_vision,
            .repetition = repetition,
            .idol = idol,
            .vonly = vonly,
            .muse = muse,
            .a = a,
            .idol_decoder = idol_decoder,
            .glm_moe = glm_moe,
            .zonos3 = zonos3,
            .hy4_ihc_hc = hy4_ihc_hc,
            .topk_rows = topk_rows,
            .sparse_index = sparse_index,
            .sparse_index_r8 = sparse_index_r8,
            .sparse_attn = sparse_attn,
            .hy4_route_rows = hy4_route_rows,
            .hy4_engram_fp8 = hy4_engram_fp8,
            .hy4_mla_paged = hy4_mla_paged,
            .hy4_index_paged = hy4_index_paged,
            .ripple = ripple,
            .ripple_draft = ripple_draft,
            .sparse_rows = sparse_rows,
            .tfq3_mma = tfq3_mma,
            .tfq5_grouped = tfq5_grouped,
            .tfq5_mma = tfq5_mma,
            .tfq5_shared = tfq5_shared,
            .tfq6_a8 = tfq6_a8,
            .sparse_pool = sparse_pool,
            .release = release,
            .release_ex = release_ex,
            .qsa_cl = qsa_cl,
            .fitq = fitq,
            .qmmf_quarter = qmmf_quarter,
            .exl3_mul1_k8 = exl3_mul1_k8,
            .exl3_mul1_rot = exl3_mul1_rot,
            .exl3_mul1_prompt = exl3_mul1_prompt,
            .fitq2 = fitq2,
            .flashnext_scale_idx = flashnext_scale_idx,
            .ling = ling,
            .nemochonk_exl3 = nemochonk_exl3,
            .nemochonk_fq2 = nemochonk_fq2,
            .nemochonk_tp = nemochonk_tp,
            .nemochonk_dsa_topk = nemochonk_dsa_topk,
            .nemochonk_head_screen = nemochonk_head_screen,
            .muse_glimmer = muse_glimmer,
            .sioq_v098 = sioq_v098,
            .tfq3_grouped = tfq3_grouped,
        };
    }

    pub fn deinit(sets: Sets) void {
        sets.nemochonk_head_screen.deinit();
        sets.nemochonk_dsa_topk.deinit();
        sets.nemochonk_tp.deinit();
        sets.nemochonk_fq2.deinit();
        sets.nemochonk_exl3.deinit();
        sets.sioq_v098.deinit();
        sets.exl3_mul1_prompt.deinit();
        sets.fitq2.deinit();
        sets.exl3_mul1_rot.deinit();
        sets.exl3_mul1_k8.deinit();
        sets.qmmf_quarter.deinit();
        sets.fitq.deinit();
        sets.qsa_cl.deinit();
        sets.release_ex.deinit();
        sets.release.deinit();
        sets.tfq3_mma.deinit();
        sets.tfq5_grouped.deinit();
        sets.tfq5_mma.deinit();
        sets.tfq6_a8.deinit();
        sets.tfq5_shared.deinit();
        sets.sparse_rows.deinit();
        sets.hy4_mla_paged.deinit();
        sets.hy4_index_paged.deinit();
        sets.tfq3_grouped.deinit();
        sets.hy4_route_rows.deinit();
        sets.sparse_attn.deinit();
        sets.sparse_pool.deinit();
        sets.sparse_index_r8.deinit();
        sets.sparse_index.deinit();
        sets.topk_rows.deinit();
        sets.hy4_engram_fp8.deinit();
        sets.hy4_ihc_hc.deinit();
        sets.zonos3.deinit();
        sets.glm_moe.deinit();
        sets.idol_decoder.deinit();
        sets.idol.deinit();
        sets.vonly.deinit();
        sets.ripple_draft.deinit();
        sets.ripple.deinit();
        if (sets.nc_vision) |set| set.deinit();
        if (sets.dsv41_top_positions) |set| set.deinit();
        if (sets.clef) |set| set.deinit();
        sets.joint_schema.deinit();
        sets.repetition.deinit();
        sets.muse.destroy(sets.a);
        sets.muse_glimmer.deinit();
        sets.ling.deinit();
        sets.prompt.deinit();
        sets.gpa.destroy(sets.prompt);
        if (sets.ernie_bulk) |set| set.deinit();
        sets.shared_down.deinit();
        sets.many.deinit();
        sets.gpa.destroy(sets.many);
        sets.tfq5.deinit();
        sets.exl3.deinit();
        sets.gpa.destroy(sets.exl3);
        sets.flashnext_dflash2_batch.deinit();
        sets.flashnext_dflash2.deinit();
        sets.flashnext.deinit();
        sets.grouped.deinit();
        sets.gpa.destroy(sets.grouped);
        sets.modelopt.deinit();
        sets.qwen3_asr.deinit();
        sets.nemo_audio.deinit();
        sets.glm_vision.deinit();
        sets.moss.deinit();
        sets.inkling2.deinit();
        sets.minimax.deinit();
        sets.pocket.deinit();
        sets.ernie5_5_head.deinit();
        sets.ernie5_5_index.deinit();
        sets.ernie5_5_hca_attn.deinit();
        sets.ernie5_5_vha_gathered.deinit();
        sets.ernie5_5_vha.deinit();
        sets.ernie5_5_inv_rope.deinit();
        sets.ernie5_5_out_gate.deinit();
        sets.ernie5_5_moe.deinit();
        sets.ernie5_5_dsp_tap.deinit();
        sets.ernie5_5_dsp_pick.deinit();
        sets.ernie5_5_dsp_halves.deinit();
        sets.ernie5_5_hca_lists.deinit();
        sets.ernie5_5_moe_own.deinit();
        sets.ernie5_5_draw.deinit();
        sets.ernie5_5_hca.deinit();
        sets.ernie5_5_mhc.deinit();
        sets.nvfp4_round.deinit();
        sets.nemotron_decision.deinit();
        sets.gigachat4_norm.deinit();
        sets.bf16_experts.deinit();
        sets.flashnext_scale_idx.deinit();
        sets.mxfp4_experts.deinit();
    }

    /// Initializes `First` then `Second`, ensuring `First.deinit()` runs if `Second.init()` fails.
    pub fn initPair(comptime First: type, comptime Second: type, gpu: anytype, s: anytype, a: std.mem.Allocator, list: anytype) !struct { *First, *Second } {
        const first = try First.init(gpu, s, a, list);
        errdefer first.deinit();
        const second = try Second.init(gpu, s, a, list);
        return .{ first, second };
    }
};

test "contract family sets: ZONOS3 cleans up when the next family set fails to initialize" {
    const FakeFirst = struct {
        cleaned: *usize,
        pub fn init(cleaned: *usize, _: void, _: std.mem.Allocator, _: void) !*@This() {
            const p = try std.testing.allocator.create(@This());
            p.* = .{ .cleaned = cleaned };
            return p;
        }
        pub fn deinit(self: *@This()) void {
            self.cleaned.* += 1;
            std.testing.allocator.destroy(self);
        }
    };
    const FailingSecond = struct {
        pub fn init(_: *usize, _: void, _: std.mem.Allocator, _: void) !*@This() {
            return error.InitFailed;
        }
    };
    var cleaned: usize = 0;
    try std.testing.expectError(error.InitFailed, Sets.initPair(FakeFirst, FailingSecond, &cleaned, {}, std.testing.allocator, {}));
    try std.testing.expectEqual(@as(usize, 1), cleaned);
}
