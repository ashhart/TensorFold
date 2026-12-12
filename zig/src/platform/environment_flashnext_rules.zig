//! Flash Next CUDA MTP drafter weight format environment rule.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_FLASHNEXT_MTP_WEIGHTS", .scope = .flashnext, .kind = .word, .words = &.{ "checkpoint", "mxfp8" }, .forms = "checkpoint or mxfp8 (unset or blank keeps checkpoint, the rows as stored; mxfp8 re-codes the drafter's BF16 linears on CUDA, less its two fusion projections and shared expert)" },
    .{ .name = "TF_FLASHNEXT_HEAD_MXFP8", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; MXFP8 lm_head re-code host contract, 1 is refused until a backend loads it)" },
    .{ .name = "TF_FLASHNEXT_GDN_VSPLIT", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; parallel-V bit-exact GDN prefill fn_gdn_chain_v8 on Qwen4-35B-A3B)" },
    .{ .name = "TF_FLASHNEXT_HEAD_SCREEN", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; certified-lossless 4-bit shadow screen on unmasked greedy Flash Next BF16 verify; set blank is invalid)" },
    .{ .name = "TF_FLASHNEXT_DENSE_QUANT", .scope = .flashnext, .kind = .word, .words = &.{ "off", "mxfp8", "nvfp4", "mxfp8_attn_nvfp4_ffn" }, .forms = "off, mxfp8, nvfp4 or mxfp8_attn_nvfp4_ffn (unset or blank keeps off, the dense BF16 bits as stored; the others re-code the target's GDN, attention and shared-expert linears on CUDA at load, attention as MXFP8 and shared experts as NVFP4 under the last)" },
};
