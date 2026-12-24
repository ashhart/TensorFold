//! Qwen4 SiOQ v0.9.8 environment settings (all read via environment.read).
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_QWEN4_PLE_DIR", .scope = .common, .kind = .path, .forms = "external PLE directory path without control characters for pure-SiOQ packs omitting inline PLE shards" },
    .{ .name = "TF_SIOQ_RESET_NVFP4", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 enables canonical ReSET nvfp4r decode on sm_12x)" },
    .{ .name = "TF_QWEN4_CUDA_MOE_PROMPT", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables tile=64 grouped NVFP4 prompt MoE for rows > 16 on CUDA SiOQ)" },
    .{ .name = "TF_QWEN4_SIOQ_HI_LM_HEAD", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; 1 allows quantized HI lm_head from standalone dense_sioq_hi.sioq sidecar)" },
    .{ .name = "TF_QWEN4_SIOQ_NAX_MIN_ROWS", .scope = .metal, .kind = .u32, .forms = "whole row threshold (default 16 dense, 32 HSQ4 / 64 Pop25 MoE) for Metal 4.1 NAX SiOQ kernels" },
    .{ .name = "TF_QWEN4_HSQ4_COAL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; coalesced warp-per-row HSQ4 MoE kernels on Metal pure-SiOQ)" },
    .{ .name = "TF_QWEN4_HSQ4_COAL_MIN", .scope = .metal, .kind = .u32, .forms = "minimum rows for coalesced HSQ4 MoE kernels on Metal pure-SiOQ (default 1)" },
    .{ .name = "TF_QWEN4_HI6_COAL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; coalesced warp-per-row HI6 MoE kernels on Metal pure-SiOQ)" },
};
