//! tf-cuda-test kernel-contract: the images the records name, and gate 5 on this GPU.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const options = @import("contract_options");
const check = @import("check.zig");
const shard = @import("contract_shard.zig");

const contract = core.contract;
const limits = contract.limits;
const registry = contract.registry;
const kk = cuda.kernels;
const diff_images = @import("diffusion_cuda").images;

const controls = struct {
    pub const bytes align(16) = @embedFile("fatbin_contract_controls").*;
};

const volta_controls = struct {
    pub const bytes align(16) = @embedFile("fatbin_contract_volta_controls").*;
};

const h3_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_h3").*;
};

const clef_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_clef_cuda").*;
};

const nc_vision_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_nc_vision").*;
};

const h3_image_decoder = struct {
    pub const bytes align(16) = @embedFile("fatbin_h3_image_decoder").*;
};

const h3_image_prompt = struct {
    pub const bytes align(16) = @embedFile("fatbin_h3_image_prompt").*;
};

const thor_union_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_union").*;
};

const thor_vl1_mask_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_thor_vl1_mask").*;
};

const ling_glue_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_ling_glue").*;
};

const ling_act_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_ling_act").*;
};

const glm_kv_ranks_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_glm_kv_ranks").*;
};

const hy4_fitq2_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_hy4_fitq2").*;
};

const nc_exl3_dense_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_nc_exl3_dense").*;
};

const nc_exl3_moe_dec_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_nc_exl3_moe_dec").*;
};

const nc_exl3_moe_prefill_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_nc_exl3_moe_prefill").*;
};

const nc_tp_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_nc_tp").*;
};

const nc_dsa_topk_par_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_nc_dsa_topk_par").*;
};

const nc_head_screen_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_nc_head_screen").*;
};

const mg_vision_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_muse_glimmer_vision").*;
};

const mg_dflash2_image = struct {
    pub const bytes align(16) = @embedFile("fatbin_muse_glimmer_dflash2").*;
};

/// The named embedded image; only contract_controls may select the planted controls.
pub fn image(name: []const u8) error{UnknownContractImage}![]const u8 {
    if (std.mem.eql(u8, name, "flashnext_gdn_vsplit")) return kk.flashnext_gdn_vsplit;
    if (@import("contract_deepseek_images.zig").image(name)) |bytes| return bytes;
    inline for (.{ "l2pf", "l2pace" }) |n|
        if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "qwen35_mhc")) return kk.qwen35_mhc;
    if (std.mem.eql(u8, name, "qwen35_loop")) return kk.qwen35_loop;
    if (std.mem.eql(u8, name, "window_rows")) return kk.window_rows;
    if (std.mem.eql(u8, name, "joint_schema")) return kk.joint_schema;
    if (std.mem.eql(u8, name, "clef_cuda")) return &clef_image.bytes;
    if (std.mem.eql(u8, name, "nc_vision")) return &nc_vision_image.bytes;
    if (std.mem.eql(u8, name, "fp8_experts")) return kk.fp8_experts;
    if (std.mem.eql(u8, name, "q4wide_fp8")) return @import("q4wide_kernels").q4wide_fp8;
    if (std.mem.eql(u8, name, "mla")) return kk.mla;
    if (std.mem.eql(u8, name, "ricursive_tp2")) return kk.ricursive_tp2;
    if (std.mem.eql(u8, name, "ricursive_tp2_draft")) return kk.ricursive_tp2_draft;
    if (std.mem.eql(u8, name, "roce_gather")) return kk.roce_gather;
    if (std.mem.eql(u8, name, "ling_glue")) return &ling_glue_image.bytes;
    if (std.mem.eql(u8, name, "ling_act")) return &ling_act_image.bytes;
    if (std.mem.eql(u8, name, "glm_kv_ranks")) return &glm_kv_ranks_image.bytes;
    if (std.mem.eql(u8, name, "nc_exl3_dense")) return &nc_exl3_dense_image.bytes;
    if (std.mem.eql(u8, name, "nc_exl3_moe_dec")) return &nc_exl3_moe_dec_image.bytes;
    if (std.mem.eql(u8, name, "nc_exl3_moe_prefill")) return &nc_exl3_moe_prefill_image.bytes;
    if (std.mem.eql(u8, name, "nc_tp")) return &nc_tp_image.bytes;
    if (std.mem.eql(u8, name, "nc_dsa_topk_par")) return &nc_dsa_topk_par_image.bytes;
    if (std.mem.eql(u8, name, "nc_head_screen")) return &nc_head_screen_image.bytes;
    if (std.mem.eql(u8, name, "muse_glimmer_vision")) return &mg_vision_image.bytes;
    if (std.mem.eql(u8, name, "muse_glimmer_dflash2")) return &mg_dflash2_image.bytes;
    if (std.mem.eql(u8, name, "p2p_collective")) return kk.p2p_collective;
    if (std.mem.eql(u8, name, "h3")) return &h3_image.bytes;
    if (std.mem.eql(u8, name, "flashnext_hcn")) return kk.flashnext_hcn;
    inline for (.{ "flashnext_gdn_qwen4", "flashnext_batch_qwen4", "flashnext_hc_qwen4", "flashnext_hcn_qwen4", "flashnext_batch_h4", "flashnext_batch_qwen4_h4" }) |n|
        if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "h3_image_decoder")) return &h3_image_decoder.bytes;
    if (std.mem.eql(u8, name, "h3_image_prompt")) return &h3_image_prompt.bytes;
    if (std.mem.eql(u8, name, "thor_union")) return &thor_union_image.bytes;
    if (std.mem.eql(u8, name, "thor_vl1_mask")) return &thor_vl1_mask_image.bytes;
    inline for (.{ "exlr8", "exlr8_dense", "affine8" }) |n|
        if (std.mem.eql(u8, name, n)) return @field(kk, n);
    inline for (.{ "q4wide_dense", "qwen4_prompt_state" }) |n| if (std.mem.eql(u8, name, n)) return @field(@import("q4wide_kernels"), n);
    inline for (.{ "qwen4_projection", "qwen4_hc", "qwen4_gdn", "qwen4_ple", "qwen4_paged_attn", "gemma4_ple", "gemma4_moe" }) |n|
        if (std.mem.eql(u8, name, n)) return @field(kk, n);
    inline for (.{ "tree_round", "act_rows", "gdn_prep", "gdn_prefill", "qk_rows", "norms", "moe", "experts", "qwen36_mtp", "nemotron_attention", "nemotron_route", "nemotron_latent", "qmm_group", "qmm_prefill", "qmm_volta", "lane_gemv", "prompt16", "qmmf", "ck_experts", "nvfp4_experts", "nvfp4_experts_tile", "nvfp4_experts32", "rank_sum", "prefill_attention", "prefill_attention_volta", "vit", "embed_rows", "nvfp4_round", "sparse_rows", "sparse_pool", "route_rows", "flashnext_gdn", "flashnext_batch", "flashnext_hc", "flashnext_attn", "flashnext_mtp", "qwen_vision", "exl3_linear", "exl3_experts", "exl3_candidate", "experts3", "experts3_prefill", "drama3", "drama3_fp8", "drama3_codec", "glm_mm", "glm_dflash", "glm_glue", "glm_ops", "glm_index", "nemotron_mamba", "sample", "qwen35", "qwen35_bf16_rows", "qwen35_keep", "qwen35_kv8", "w4a8_prefill", "qwen35_draft", "ck_lane", "gdn_train", "train_q4", "train_attn", "flashnext_train", "train", "attn_train", "qwen27_train", "tree_attention", "block_attention", "topk_rows", "sparse_index", "sparse_index_r1", "window_attention", "window_pages", "window_vonly", "moe_glue", "dense_rows", "qmm", "flashnext_fact", "flashnext_hcf", "flashnext_fexp", "experts_rows", "nemotron_ops", "minimax_m3", "minimax_m3_attn", "experts_bf16", "experts_mxfp4", "nemo_audio", "moss_image", "glm_vision", "idol", "idol_decoder", "lfm3", "lfm2_moe", "lfm2", "dots_mocr", "muse_glue", "muse_attention", "muse_linear", "muse_experts2", "muse_dflash", "muse_dflash2", "muse_glimmer_nvfp4", "ricursive", "ricursive_prep" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    inline for (.{ "inkling2_attn", "inkling2_pattn", "inkling2_ops", "inkling2_rows", "inkling2_experts", "inkling2_modelopt", "inkling2_loop_math", "inkling2_vision", "inkling2_dspark", "inkling2_dflash2" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    inline for (.{ "moss_image_decoder", "moss_image_encoder", "sparse_attention" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    inline for (.{ "zonos3", "zonos3_codec", "zonos3_encoder", "zonos3_teacher" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "ernie5_5_head")) return kk.ernie5_5_head;
    if (std.mem.eql(u8, name, "ernie5_5_index")) return kk.ernie5_5_index;
    if (std.mem.eql(u8, name, "ernie5_5_mhc")) return kk.ernie5_5_mhc;
    if (std.mem.eql(u8, name, "ernie5_5_hca")) return kk.ernie5_5_hca;
    if (std.mem.eql(u8, name, "ernie5_5_hca_attn")) return kk.ernie5_5_hca_attn;
    if (std.mem.eql(u8, name, "ernie5_5_moe")) return kk.ernie5_5_moe;
    if (std.mem.eql(u8, name, "ernie5_5_dspark")) return kk.ernie5_5_dspark;
    if (std.mem.eql(u8, name, "gigachat4_norm")) return kk.gigachat4_norm;
    if (std.mem.eql(u8, name, "nemotron_decision")) return kk.nemotron_decision;
    inline for (.{ "hy4_hc", "hy4_ihc_fused" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "tfq3")) return kk.tfq3;
    if (std.mem.eql(u8, name, "tfq3_moe")) return kk.tfq3_moe;
    if (std.mem.eql(u8, name, "tfq3_grouped")) return kk.tfq3_grouped;
    if (std.mem.eql(u8, name, "tfq4")) return kk.tfq4;
    inline for (.{ "tfq5", "tfq6" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "ergo")) return kk.ergo;
    inline for (.{ "hy4_route", "hy4_rows", "hy4_dfly2_glue" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "hy4_fitq2")) return &hy4_fitq2_image.bytes;
    if (std.mem.eql(u8, name, "fn_int4")) return kk.fn_int4;
    inline for (.{ "fitq_load", "fitq_rot", "fitq_dec", "fitq_pre", "fitq_fuse", "fitq_moe", "fitq_mix" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "utq")) return kk.utq;
    inline for (.{ "sioq_hi6_decode", "sioq_hi6_prefill", "sioq_hi6_quant", "sioq_hi6_reset", "sioq_hsq4_decode", "sioq_hsq4_moe", "sioq_hsq4_prefill", "sioq_hsq4_quant" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "hy4_engram_fp8")) return kk.hy4_engram_fp8;
    inline for (.{ "hy4_mla_paged", "hy4_mla_attn_paged", "hy4_mla_c2" }) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "hy4_index_paged")) return kk.hy4_index_paged;
    if (std.mem.eql(u8, name, "ricursive_dflash2_attn")) return kk.ricursive_dflash2_attn;
    if (std.mem.eql(u8, name, "ricursive_dflash2")) return kk.ricursive_dflash2;
    if (std.mem.eql(u8, name, "flashnext_loop")) return kk.flashnext_loop;
    if (std.mem.eql(u8, name, "flashnext_dflash2")) return kk.flashnext_dflash2;
    inline for (.{ "qwen_image", "qwen_image_vae", "qwen_image_nvfp4", "ideogram46", "ideogram46_vae", "ideogram46_nvfp4" }) |n| if (std.mem.eql(u8, name, n)) return @field(diff_images, n);
    inline for (.{"uocr"}) |n| if (std.mem.eql(u8, name, n)) return @field(kk, n);
    if (std.mem.eql(u8, name, "contract_controls")) return if (options.controls) &controls.bytes else &.{};
    if (std.mem.eql(u8, name, "contract_volta_controls")) return if (@hasDecl(options, "volta_controls") and options.volta_controls) &volta_controls.bytes else &.{};
    return error.UnknownContractImage;
}

fn imageForSm(name: []const u8, sm: u32) []const u8 {
    return if (sm == 70 and std.mem.eql(u8, name, "contract_controls")) "contract_volta_controls" else name;
}

/// Gate 5 on this GPU, each record of `sh`'s share against its loaded function; plain words pick, `-word`s keep all.
pub fn live(gpu: check.Gpu, only: []const []const u8, sh: shard.Shard, coverage: *shard.Coverage) !usize {
    const after = @import("contract_after.zig");
    const full = !after.filtered(only);
    var n: usize = 0;
    const sm: u32 = @intCast(try gpu.ctx.capability());
    const audits = full and sh.index == 0 and sm != 70;
    if (audits) n = try registry.checkCuda(gpu.gpa, &registry.all_cuda, false);
    if (audits) std.debug.print("{s} limits: {d} registered CUDA launches against sm_80/86/89/120/121, {d} problems\n", .{ if (n == 0) "PASS" else "FAIL", registry.all_cuda.len, n });
    const t = limits.target(sm) orelse {
        std.debug.print("N/A  limits live: sm_{d} is not a target the records cover\n", .{sm});
        return n;
    };
    const at: ?usize = for (limits.sms, 0..) |recorded, i| {
        if (recorded.sm == sm) break i;
    } else null;
    const dev = [_]struct { []const u8, cuda.abi.DeviceAttribute, u32 }{
        .{ "most shared bytes a block (opt-in)", .max_shared_memory_per_block_optin, t.smem_optin },
        .{ "threads a block", .max_threads_per_block, t.threads },
    };
    if (sh.index == 0) for (dev) |d| {
        const got: u32 = @intCast(try gpu.ctx.attribute(d[1]));
        if (got != d[2]) n += 1;
        std.debug.print("{s} limits live sm_{d} {s}: the driver says {d}, the table {d}\n", .{ if (got == d[2]) "PASS" else "FAIL", sm, d[0], got, d[2] });
    };
    var said: ?limits.Nvcc = null;
    const base_len = if (sm == 70) contract.volta_cuda_records.sm70.len else registry.all_cuda.len;
    const list: []const registry.CudaRecord = if (sm == 70)
        &(contract.volta_cuda_records.sm70 ++ registry.cuda_controls)
    else
        &(registry.all_cuda ++ registry.cuda_controls);
    for (list, 0..) |r, idx| {
        const control = idx >= base_len;
        if (!full and !after.wanted(r.launch.name, only)) continue;
        coverage.of += 1;
        if (!sh.owns(coverage.of - 1)) continue;
        coverage.ran += 1;
        if (!control and (t.sm < r.launch.min_sm or (r.launch.max_sm != 0 and t.sm > r.launch.max_sm))) continue;
        if (!control and at != null and registry.targetDecision(r, t, r.usage[at.?]) != .applicable) continue;
        const img_name = imageForSm(r.launch.image, sm);
        const bytes = image(img_name) catch |err| {
            std.debug.print("FAIL kernel-contract: unknown image name: {s}\n", .{img_name});
            return err;
        };
        const rel = if (at != null) try built(gpu.gpa, bytes, sm) else null;
        if (at != null) {
            const set = registry.setFor(rel);
            if (said == null or !std.meta.eql(said.?, set)) records("live", rel, set);
            said = set;
        }
        var mod = try cuda.Module.load(gpu.d, bytes);
        defer mod.unload();
        const sym = try gpu.gpa.dupeSentinel(u8, r.launch.symbol, 0);
        defer gpu.gpa.free(sym);
        const f = try mod.function(sym);
        const regs: u32 = @intCast(try f.attribute(.num_regs));
        const static: u32 = @intCast(try f.attribute(.shared_size_bytes));
        const most: u32 = @intCast(try f.attribute(.max_threads_per_block));
        if (at == null) {
            const usage: limits.Usage = .{ .regs = regs, .static = static, .bound = most };
            if (!control and registry.targetDecision(r, t, usage) != .applicable) continue;
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(gpu.gpa);
            const red = try limits.cuda(auditLaunch(r.launch, sm), usage, t, &out, gpu.gpa);
            if ((control and red == 0) or (!control and red != 0)) n += 1;
            std.debug.print("{s} limits live sm_{d} {s}: {d} registers, {d} static shared bytes, bound {d}{s}", .{
                if (control) (if (red == 0) "MISSED" else "RED ") else if (red == 0) "PASS" else "FAIL",
                sm,
                r.launch.name,
                regs,
                static,
                most,
                if (red == 0) "\n" else ": ",
            });
            if (red != 0) std.debug.print("{s}", .{out.items});
            continue;
        }
        const want = registry.usageFor(r, rel)[at.?];
        const fits = r.launch.threads <= most and static + r.launch.dynamic <= t.smem_optin;
        const current = want.regs == regs and want.static == static;
        if (!control and !(fits and current)) n += 1;
        if (control and fits) n += 1;
        const word = if (control) (if (fits) "MISSED" else "RED ") else if (fits and current) "PASS" else "FAIL";
        std.debug.print("{s} limits live {s}: {d} threads launched, the driver allows {d}; {d} registers, {d} + {d} shared bytes (recorded {d}, {d})\n", .{ word, r.launch.name, r.launch.threads, most, regs, static, r.launch.dynamic, want.regs, want.static });
    }
    return n;
}

/// The nvcc release that built a fatbin's image for `sm`, else the one its images agree on (null: none names one).
fn built(a: std.mem.Allocator, bytes: []const u8, sm: u32) !?limits.Nvcc {
    return contract.cubin.releaseFor(a, bytes, sm);
}

/// Says which compiler's records an audit compares against, and why.
fn records(what: []const u8, rel: ?limits.Nvcc, set: limits.Nvcc) void {
    if (rel) |v| {
        const own = std.meta.eql(v, set);
        std.debug.print("INFO limits {s}: images built by nvcc {d}.{d}, checked against nvcc {d}.{d}'s records{s}\n", .{ what, v.major, v.minor, set.major, set.minor, if (own) "" else " (the newest set at or below it)" });
    } else std.debug.print("INFO limits {s}: the images name no nvcc release; checked against nvcc {d}.{d}'s records\n", .{ what, set.major, set.minor });
}

/// Only sm_110 cubins need the loader's raised shared-memory limit for these launches.
fn auditLaunch(launch: limits.CudaLaunch, sm: u32) limits.CudaLaunch {
    if (sm != 110) return launch;
    const raised = [_][]const u8{
        "qmmf FP8 64-row tile", // zig/src/cuda/qmmf.zig:147
        "qmmf FP8 64-row tile, cluster of 8", // zig/src/cuda/qmmf.zig:147
        "qmmf BF16 32-row tile", // zig/src/cuda/qmmf.zig:147
        "qmmf BF16 32-row tile, cluster of 8", // zig/src/cuda/qmmf.zig:147
        "qmmf BF16 32-row tile, fused slices", // zig/src/cuda/qmmf.zig:225
        "qmmf shared down 32 stride", // zig/src/cuda/qmmf.zig:189
        "prompt16 FP8", // zig/src/cuda/nvfp4.zig:122
        "qmmf FP8 fp32 out 64-row tile", // zig/src/cuda/qmmf.zig:147
        "qmmf FP8 fp32 out 64-row tile, cluster of 8", // zig/src/cuda/qmmf.zig:147
        "qmmf FP8 fp32 out 64-row tile, fused slices", // zig/src/cuda/qmmf.zig:151
        "qmmf BF16 fp32 out 32-row tile", // zig/src/cuda/qmmf.zig:147
        "qmmf BF16 fp32 out 32-row tile, cluster of 8", // zig/src/cuda/qmmf.zig:147
        "qmmf BF16 fp32 out 32-row tile, fused slices", // zig/src/cuda/qmmf.zig:225
        "h3 h3_attention", // zig/src/families/h3/cuda.zig:97
    };
    for (raised) |name| if (std.mem.eql(u8, launch.name, name)) {
        var result = launch;
        result.opt_in = true;
        return result;
    };
    return launch;
}

/// Optional SMS and IMAGE narrow checks; RECORD rows retain unselected SM measurements.
fn keep(a: std.mem.Allocator, line: *std.ArrayList(u8), r: registry.CudaRecord, compiler: ?limits.Nvcc, i: usize) !void {
    const u = registry.usageFor(r, compiler)[i];
    try line.print(a, ".{{ .regs = {d}, .static = {d}, .bound = {d} }}, ", .{ u.regs, u.static, u.bound });
}

const TargetSelection = struct {
    indices: [limits.sms.len]usize = undefined,
    len: usize = 0,
};

fn selectTargets(raw: ?[]const u8) !TargetSelection {
    var selected: TargetSelection = .{};
    if (raw) |text| {
        var parts = std.mem.splitScalar(u8, text, ',');
        while (parts.next()) |part| {
            if (part.len == 0) return error.InvalidSmSelection;
            const sm = std.fmt.parseInt(u32, part, 10) catch return error.InvalidSmSelection;
            const index = for (limits.sms, 0..) |target, i| {
                if (target.sm == sm) break i;
            } else return error.UnsupportedSmSelection;
            for (selected.indices[0..selected.len]) |prior| {
                if (prior == index) return error.DuplicateSmSelection;
            }
            if (selected.len == selected.indices.len) return error.InvalidSmSelection;
            selected.indices[selected.len] = index;
            selected.len += 1;
        }
        if (selected.len == 0) return error.InvalidSmSelection;
    } else {
        for (limits.sms, 0..) |_, i| {
            selected.indices[selected.len] = i;
            selected.len += 1;
        }
    }
    return selected;
}

pub fn fatbins(gpu: check.Gpu, dir: []const u8, sms: ?[]const u8, only_image: ?[]const u8) !void {
    const a = gpu.gpa;
    const selected = try selectTargets(sms);
    var n: usize = 0;
    var said: ?limits.Nvcc = null;
    const mode_path = try std.fmt.allocPrint(a, "{s}/norms.fatbin", .{dir});
    defer a.free(mode_path);
    const mode_bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, mode_path, a, .limited(1 << 28));
    defer a.free(mode_bytes);
    const mode_images = try contract.cubin.images(a, mode_bytes);
    defer contract.cubin.freeImages(a, mode_images);
    var release = false;
    var thor = false;
    var volta = false;
    for (mode_images) |img| {
        thor = thor or img.sm == 110;
        volta = volta or img.sm == 70;
        for (limits.sms) |t| release = release or img.sm == t.sm;
    }
    if (sms != null) for (selected.indices[0..selected.len]) |i| {
        const sm = limits.sms[i].sm;
        const found = for (mode_images) |img| {
            if (img.sm == sm) break true;
        } else false;
        if (!found) {
            std.debug.print("FAIL kernel-contract-limits: requested sm_{d} is absent from {s}/norms.fatbin\n", .{ sm, dir });
            return error.SelectedSmMissing;
        }
    };
    if (!release and !thor and !volta) return error.NoKnownSmInFatbins;
    var matched_image = only_image == null;
    if (release or thor) for (registry.all_cuda ++ registry.cuda_controls, 0..) |r, idx| {
        if (only_image) |name| {
            if (!std.mem.eql(u8, r.launch.image, name)) continue;
            matched_image = true;
        }
        const control = idx >= registry.all_cuda.len;
        const any_target = for (limits.sms, 0..) |target, index| {
            if (registry.targetDecision(r, target, r.usage[index]) == .applicable) break true;
        } else false;
        const thor_target = thor and r.launch.min_sm <= 110 and (r.launch.max_sm == 0 or r.launch.max_sm >= 110);
        if (!control and !(release and any_target) and !thor_target) {
            std.debug.print("N/A limits {s}: no applicable target\n", .{r.launch.name});
            continue;
        }
        const path = try std.fmt.allocPrint(a, "{s}/{s}.fatbin", .{ dir, r.launch.image });
        defer a.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(gpu.io, path, a, .limited(1 << 28)) catch |err| {
            std.debug.print("FAIL limits {s}: missing fatbin {s} (build fatbins and kernel-contract-fatbins)\n", .{ r.launch.name, path });
            return err;
        };
        defer a.free(bytes);
        const imgs = try contract.cubin.images(a, bytes);
        defer contract.cubin.freeImages(a, imgs);
        const compiler: ?limits.Nvcc = if (imgs.len > 0) try contract.cubin.release(a, imgs[0].elf) else null;
        var line: std.ArrayList(u8) = .empty;
        defer line.deinit(a);
        if (release) for (selected.indices[0..selected.len]) |i| {
            const t = limits.sms[i];
            const decision = registry.targetDecision(r, t, r.usage[i]);
            if (!control and decision != .applicable) {
                std.debug.print("N/A limits {s} sm_{d}: {t}\n", .{ r.launch.name, t.sm, decision });
                try keep(a, &line, r, compiler, i);
                continue;
            }
            const img = for (imgs) |im| {
                if (im.sm == t.sm) break im;
            } else {
                std.debug.print("FAIL limits {s}: {s} holds no sm_{d} image (build with -Dsm=80,86,89,120,121)\n", .{ r.launch.name, path, t.sm });
                n += 1;
                try keep(a, &line, r, compiler, i);
                continue;
            };
            const ks = try contract.cubin.kernels(a, img.elf, t.sm);
            defer a.free(ks);
            const k = for (ks) |kv| {
                if (std.mem.eql(u8, kv.name, r.launch.symbol)) break kv;
            } else return error.SymbolNotInImage;
            const rel = try contract.cubin.release(a, img.elf);
            const set = registry.setFor(rel);
            if (said == null or !std.meta.eql(said.?, set)) records("fatbins", rel, set);
            said = set;
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            const measured = registry.targetDecision(r, t, k.usage);
            if (!control and measured != .applicable) {
                std.debug.print("N/A limits {s} sm_{d}: {t}\n", .{ r.launch.name, t.sm, measured });
                try keep(a, &line, r, compiler, i);
                continue;
            }
            const problems = try limits.cuda(r.launch, k.usage, t, &out, a);
            const current = std.meta.eql(k.usage, registry.usageFor(r, rel)[i]);
            if (!control and !current) n += 1;
            if (control and problems == 0) n += 1;
            if (!control) n += problems;
            std.debug.print("{s} limits sm_{d} {s}: {d} registers, {d} static shared bytes, bound {d} (record {s}){s}", .{ if (control) (if (problems == 0) "MISSED" else "RED ") else if (problems == 0) "PASS" else "FAIL", t.sm, r.launch.name, k.usage.regs, k.usage.static, k.usage.bound, if (current) "current" else "stale", if (out.items.len > 0) ": " else "\n" });
            if (out.items.len > 0) std.debug.print("{s}", .{out.items});
            try line.print(a, ".{{ .regs = {d}, .static = {d}, .bound = {d} }}, ", .{ k.usage.regs, k.usage.static, k.usage.bound });
        };
        if (thor_target) {
            const t = limits.target(110).?;
            const img = for (imgs) |im| {
                if (im.sm == 110) break im;
            } else {
                std.debug.print("FAIL limits {s}: {s} holds no sm_110 image\n", .{ r.launch.name, path });
                n += 1;
                continue;
            };
            const ks = try contract.cubin.kernels(a, img.elf, 110);
            defer a.free(ks);
            const k = for (ks) |kv| {
                if (std.mem.eql(u8, kv.name, r.launch.symbol)) break kv;
            } else return error.SymbolNotInImage;
            const decision = registry.targetDecision(r, t, k.usage);
            if (!control and decision != .applicable) {
                std.debug.print("N/A limits {s} sm_110: {t}\n", .{ r.launch.name, decision });
            } else {
                var out: std.ArrayList(u8) = .empty;
                defer out.deinit(a);
                const problems = try limits.cuda(auditLaunch(r.launch, 110), k.usage, t, &out, a);
                if (control and problems == 0) n += 1;
                if (!control) n += problems;
                std.debug.print("{s} limits sm_110 {s}: {d} registers, {d} static shared bytes, bound {d}{s}", .{
                    if (control) (if (problems == 0) "MISSED" else "RED ") else if (problems == 0) "PASS" else "FAIL",
                    r.launch.name,
                    k.usage.regs,
                    k.usage.static,
                    k.usage.bound,
                    if (problems == 0) "\n" else ": ",
                });
                if (problems != 0) std.debug.print("{s}", .{out.items});
            }
        }
        if (release) std.debug.print("RECORD {s}: .usage = .{{ {s}}}\n", .{ r.launch.name, line.items });
    };
    if (volta) for (contract.volta_cuda_records.sm70 ++ registry.cuda_controls) |r| {
        const control = std.mem.startsWith(u8, r.launch.name, "control");
        const img_name = imageForSm(r.launch.image, 70);
        if (only_image) |name| {
            if (!std.mem.eql(u8, img_name, name)) continue;
            matched_image = true;
        }
        const path = try std.fmt.allocPrint(a, "{s}/{s}.fatbin", .{ dir, img_name });
        defer a.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, a, .limited(1 << 28));
        defer a.free(bytes);
        const imgs = try contract.cubin.images(a, bytes);
        defer contract.cubin.freeImages(a, imgs);
        const t = limits.target(70).?;
        const img = for (imgs) |im| {
            if (im.sm == 70) break im;
        } else {
            std.debug.print("FAIL limits {s}: {s} holds no sm_70 image\n", .{ r.launch.name, path });
            n += 1;
            continue;
        };
        const ks = try contract.cubin.kernels(a, img.elf, 70);
        defer a.free(ks);
        const k = for (ks) |kv| {
            if (std.mem.eql(u8, kv.name, r.launch.symbol)) break kv;
        } else return error.SymbolNotInImage;
        const decision = registry.targetDecision(r, t, k.usage);
        if (!control and decision != .applicable) {
            std.debug.print("N/A limits {s} sm_70: {t}\n", .{ r.launch.name, decision });
        } else {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            const problems = try limits.cuda(r.launch, k.usage, t, &out, a);
            if (control and problems == 0) n += 1;
            if (!control) n += problems;
            std.debug.print("{s} limits sm_70 {s}: {d} registers, {d} static shared bytes, bound {d}{s}", .{
                if (control) (if (problems == 0) "MISSED" else "RED ") else if (problems == 0) "PASS" else "FAIL",
                r.launch.name,
                k.usage.regs,
                k.usage.static,
                k.usage.bound,
                if (problems == 0) "\n" else ": ",
            });
            if (problems != 0) std.debug.print("{s}", .{out.items});
        }
    };
    if (!matched_image) return error.NoLaunchRecordsForImage;
    try check.expect(n == 0, "kernel-contract-limits: {d} problems", .{n});
    if (only_image) |name| {
        if (sms) |targets| {
            check.pass("kernel-contract-limits: every registered {s} launch fits selected SMs {s}, every control red", .{ name, targets });
        } else {
            check.pass("kernel-contract-limits: every registered {s} launch fits compiled release SMs, every control red", .{name});
        }
    } else if (sms) |targets| {
        check.pass("kernel-contract-limits: every registered launch fits selected SMs {s}, every control red", .{targets});
    } else if (volta and !release and !thor) {
        check.pass("kernel-contract-limits: every registered launch fits sm_70 from compiled cubins, every control red", .{});
    } else if (thor and !release and !volta) {
        check.pass("kernel-contract-limits: every registered launch fits sm_110 from compiled cubins, every control red", .{});
    } else if (volta) {
        check.pass("kernel-contract-limits: every registered launch fits sm_70 and the compiled release cubins, every control red", .{});
    } else if (thor) {
        check.pass("kernel-contract-limits: every registered launch fits sm_80, sm_86, sm_89, sm_110, sm_120 and sm_121, every control red", .{});
    } else {
        check.pass("kernel-contract-limits: every registered launch fits sm_80, sm_86, sm_89, sm_120 and sm_121, every control red", .{});
    }
}
