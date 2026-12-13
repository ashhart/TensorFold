//! Flash Next CUDA MTP drafter weight format environment rule.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_FLASHNEXT_MTP_WEIGHTS", .scope = .flashnext, .kind = .word, .words = &.{ "checkpoint", "mxfp8" }, .forms = "checkpoint or mxfp8 (unset or blank keeps checkpoint, the rows as stored; mxfp8 re-codes the drafter's BF16 linears on CUDA, less its two fusion projections and shared expert)" },
    .{ .name = "TF_FLASHNEXT_GDN_VSPLIT", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; parallel-V bit-exact GDN prefill fn_gdn_chain_v8 on Qwen4-35B-A3B)" },
    .{ .name = "TF_FLASHNEXT_W4A4_PREFILL", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 runs NVFP4 routed-expert prompt tiles on sm_120a FP4 mma with rows quantized to NVFP4)" },
    .{ .name = "TF_FLASHNEXT_W4A4_UP_ONLY", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 restricts TF_FLASHNEXT_W4A4_PREFILL to gate+up SwiGLU and keeps down_f32 on BF16-act FACT128)" },
};
