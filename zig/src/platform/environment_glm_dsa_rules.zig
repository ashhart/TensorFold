//! GLM-DSA Metal TP/PP and pair-mesh environment rules.
pub fn rules(comptime Rule: type) []const Rule {
    return &.{
        .{ .name = "TF_GLM_CONCURRENT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1)" },
        .{ .name = "TF_GLM_PROMPT_PROFILE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0)" },
        .{ .name = "TF_GLM_DRAFT_PROBS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1)" },
        .{ .name = "TF_GLM_DFLASH2", .scope = .metal, .kind = .path, .forms = "a DFlash2 directory path without control characters, or 0 to disable" },
        .{ .name = "TF_GLM_DFLASH2_ANE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1)" },
        .{ .name = "TF_GLM_LM_Q8", .scope = .metal, .kind = .flag, .forms = "0 or 1 (draft-only INT8 g64 lm_head instead of INT4 g64; default 0)" },
        .{ .name = "TF_GLM_AMX_PREFILL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (concurrent CPU AMX prefill co-processor; default 0)" },
        .{ .name = "TF_GLM_PREFILL_SP", .scope = .metal, .kind = .flag, .forms = "0 or 1 (Megatron Sequence-Parallel TP>=3 prefill; default 0)" },
        .{ .name = "TF_GLM_PREFILL_2MB", .scope = .metal, .kind = .flag, .forms = "0 or 1 (2-microbatch RDMA-overlapped TP>=3 prefill; default 0)" },
        .{ .name = "TF_GLM_MOE_ATOMIC", .scope = .metal, .kind = .flag, .forms = "0 or 1 (opt-in clipped fixed-point atomic MoE prompt down; default 0)" },
        .{ .name = "TF_PAIR_Q8_MIN_ROWS", .scope = .metal, .kind = .u32, .forms = "a whole row count from 0 to 4294967295 (default 32)" },
        .{ .name = "TF_PAIR_FUSED_WAIT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1)" },
        .{ .name = "TF_PAIR_INLINE_TX_MAX", .scope = .metal, .kind = .u32, .forms = "a whole byte threshold from 0 to 4294967295 (default 65536)" },
    };
}
