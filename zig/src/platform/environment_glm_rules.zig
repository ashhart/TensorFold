//! GLM stock rules: Metal, then the CUDA prompt-pass switches.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "GLM_EHPROJ_NAX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 serves GLM's MTP eh_proj on the scalar kernel)" },
    .{ .name = "TF_GLM_MIXED_NAX", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 runs mixed-width g64 routed experts in prompts on affine_mm, not the sorted rows' bytes)" },
    .{ .name = "GLM_BOUNDARY_TRACE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; GLM boundary submits and residency deltas)" },
    .{ .name = "GLM_ROUND_PROF", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1: GLM-5.3-Flash's server logs a window and host-phase summary when streams end)" },
    .{ .name = "GLM_DRAFT_HEAD_Q4", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 quantizes an 8-bit/64 GLM lm_head into an in-memory 4-bit/64 MTP draft head at load)" },
    .{ .name = "TF_GLM_KEYED_DRAFTS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (0 drafts a sampled GLM-5.3-Flash stream's MTP tokens by argmax; default 1, its keyed draw at half its temperature)" },
    .{ .name = "TF_GLM_COPY_SHARE", .scope = .glm, .kind = .flag, .forms = "0 or 1 (1, with TF_GLM_COPIES=1: copies in shared rounds take the lone ramp)" },
    .{ .name = "TF_GLM_TFQ3_GROUPED_MOE", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 0; 1 loads the opt-in TFQ3 grouped MoE, fused SwiGLU and PDL prefill image for GLM and Flash Next on CUDA)" },
    .{ .name = "TF_GLM_PROMPT_MANY", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 0; used when TF_GLM_MULTI_FILL=0)" },
    .{ .name = "TF_GLM_MULTI_FILL", .scope = .glm, .kind = .flag, .forms = "0 or 1 (default 1; 0 hands the fresh-prompt batch to TF_GLM_PROMPT_MANY)" },
};
