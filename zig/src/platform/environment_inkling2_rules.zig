//! Inkling 2 Mini Metal EXL3 profile, logging and drafter environment rules.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_EXL3_DISP", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs EXL3 dispatch and barrier totals; default 0)" },
            .{ .name = "TF_INK2_KV_SPLICE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables opt-in Inkling 2 Mini zero-RoPE delete-only copy-on-write KV splice; default 0)" },
            .{ .name = "TF_INK2_KV_SPLICE_ZERO", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 routes exact prefix hits through copy-on-write 0-length hole KV splice for parity testing; default 0)" },
            .{ .name = "TF_INK_AUTO_DRAFTER", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 auto-loads a bundled Inkling 2 Mini drafter/ or dflash2/ DFlash2 sidecar when --drafter is omitted; default 1)" },
            .{ .name = "TF_INK_DF2_CHANCES", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 records DFlash2 draft token probabilities; default 0)" },
            .{ .name = "TF_INK_DF2_CONF_LOG", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs DFlash2 confidence; default 0)" },
            .{ .name = "TF_INK_DF2_FLOOR", .scope = .metal, .kind = .real, .max = 1, .forms = "a finite probability from 0 to 1 (DFlash2 verification floor; default 0.4 in fast profile)" },
            .{ .name = "TF_INK_DF2_GUMBEL_ALPHA", .scope = .metal, .kind = .positive_real, .max = 2, .forms = "positive number <= 2 (Gumbel noise weight alpha for sampled Inkling 2 Mini DFlash2 drafting; default 0.85)" },
            .{ .name = "TF_INK_DF2_GUMBEL_COUPLE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 couples Inkling 2 Mini DFlash2 drafts on sampled streams to target keyed Gumbel-Max noise; default 1)" },
            .{ .name = "TF_INK_DF2_TREE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables fixed-budget calibrated best-first DFlash2 tree verify on Inkling 2 Mini; default 1 in fast profile, 0 in bare)" },
            .{ .name = "TF_INK_DF2_TREE_BUDGET", .scope = .metal, .kind = .u32, .min = 2, .max = 16, .forms = "integer 2..16 (total verify rows for lone Inkling 2 Mini DFlash2 tree; default 8)" },
            .{ .name = "TF_INK_DF2_TREE_SLOPE", .scope = .metal, .kind = .positive_real, .max = 4, .forms = "positive number <= 4 (initial logistic calibration slope for Inkling 2 Mini DFlash2 tree; default 0.85)" },
            .{ .name = "TF_INK_DF2_VOCAB", .scope = .metal, .kind = .path, .forms = "a path to a DFlash2 shortlist vocab table" },
            .{ .name = "TF_INK_DRAFTER", .scope = .metal, .kind = .word, .words = &.{ "dspark", "dflash2" }, .forms = "dspark or dflash2 (overrides drafter type auto-detection)" },
            .{ .name = "TF_INK_DRAFT_CONF", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 computes DSpark draft confidence; default 0)" },
            .{ .name = "TF_INK_DRAFT_CONF_LOG", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs DSpark draft confidence; default 0)" },
            .{ .name = "TF_INK_DRAFT_FLOOR", .scope = .metal, .kind = .real, .max = 1, .forms = "a finite probability from 0 to 1 (DSpark verification floor)" },
            .{ .name = "TF_INK_DRAFT_MAX_LANES", .scope = .metal, .kind = .u32, .forms = "a whole lane count (0 drafts at every width; default 12 in fast profile, 0 in bare)" },
            .{ .name = "TF_INK_FAST_PROFILE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 enables the proven Inkling 2 Mini Metal fast-path defaults when unset; set 0 to use bare defaults; default 1)" },
            .{ .name = "TF_INK_PROMPT_ROWS", .scope = .metal, .kind = .u32, .min = 128, .max = 4096, .forms = "128, 512, 1024, 2048 or 4096 (Inkling 2 Mini Metal fast-profile prompt chunk rows; default from RAM: 4096 at 32 GB or more, 512 from 20 GB, else 128)" },
            .{ .name = "TF_INK_SHARED_DRAFTS", .scope = .metal, .kind = .u32, .forms = "a whole draft cap per stream in a shared round (clamped to 1..7; default 7 in fast profile, 3 in bare)" },
            .{ .name = "TF_INK_STAGE_MS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 splits pass stages into separate command buffers for stagems logging; default 0)" },
            .{ .name = "TF_INK_STAGE_MS_PREFILL", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 extends TF_INK_STAGE_MS per-stage GPU timing to prefill chunks past 16 rows; default 0)" },
            .{ .name = "TF_INK_TAIL_HASH", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 logs prefill tail hidden hash; default 0)" },
            .{ .name = "TF_INKLING2_PACK_VRAM", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (1 packs permanent CUDA Inkling 2 Mini boot and reserved buffers via cuda.pack.Pack VMM or cuMemAlloc fallback; default 0)" },
            .{ .name = "TF_INKLING2_PROMPT_ROWS", .scope = .cuda, .kind = .u32, .min = 2048, .max = 8192, .forms = "integer 2048..8192 (CUDA Inkling 2 Mini prompt pass-row cap for 32 GB GPUs, 64-aligned; default 8192)" },
            .{ .name = "TF_INKLING2_SLIDING_V2", .scope = .cuda, .kind = .u32, .min = 0, .max = 2, .forms = "0, 1 or 2 (0 keeps default tf_ink2_attn; 1 enables 4-warp collaborative 64-key split-KV sliding decode; 2 enables 4-warp collaborative 256-key sliding decode; default 0)" },
            .{ .name = "TF_INKLING2_UNIT_SUMS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 takes Inkling 2 Mini's prompt projections, sliding-layer prompt attention, routed experts, depth mix and logits on the M5 opt-in kernels; default 0 keeps main's kernels)" },
        };
    };
}
