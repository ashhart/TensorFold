//! Flash Next CUDA opt-in settings (MTP drafter weights, parallel-V GDN, experimental union4 attention).
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_FLASHNEXT_MTP_WEIGHTS", .scope = .flashnext, .kind = .word, .words = &.{ "checkpoint", "mxfp8" }, .forms = "checkpoint or mxfp8 (unset or blank keeps checkpoint, the rows as stored; mxfp8 re-codes the drafter's BF16 linears on CUDA, less its two fusion projections and shared expert)" },
    .{ .name = "TF_FLASHNEXT_HEAD_MXFP8", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; MXFP8 lm_head re-code host contract, 1 is refused until a backend loads it)" },
    .{ .name = "TF_FLASHNEXT_GDN_VSPLIT", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; parallel-V bit-exact GDN prefill fn_gdn_chain_v8 on Qwen4-35B-A3B)" },
    .{ .name = "TF_FLASHNEXT_HEAD_SCREEN", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; certified-lossless 4-bit shadow screen on unmasked greedy Flash Next BF16 verify; set blank is invalid)" },
    .{ .name = "TF_FLASHNEXT_PLE_NF4", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1 caches FP8 n-gram shards as packed NF4 rows; lossy, set blank is invalid)" },
    .{ .name = "TF_FLASHNEXT_ATTN_UNION4", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; experimental approximate UQ=4 union sparse prompt attention fn_attn_fused_g8_union4[_paged] for G<=8 with fused gate; not bit-exact with fn_attn_fused)" },
};

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_FLASHNEXT_ATTN_UNION4", .raw = "0", .n = 0 },
        .{ .name = "TF_FLASHNEXT_ATTN_UNION4", .raw = "1", .n = 1 },
    };
}
