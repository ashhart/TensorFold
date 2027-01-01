const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The Flash Next CUDA engine's refusals in words.

        /// A load this engine refuses before it serves, in words (cuda.zig asks with no engine: `explains_open`).
        pub fn open(err: anyerror) ?[]const u8 {
            return switch (err) {
                error.FlashNextRanksOverTwo => "Flash Next on CUDA runs on 1, 2 or 4 GPUs (--tp 1, --tp 2 or --tp 4): serve with --tp 1, --tp 2 or --tp 4",
                error.FlashNextRanksNeedModelopt => "--tp 2/--tp 4 splits Flash Next's ModelOpt, EXL3 and TFQ checkpoints only; serve this MLX checkpoint on one GPU, without --tp",
                error.FlashNextRanksOnCapturedGlue => "--tp 2/--tp 4 runs Flash Next's own glue, not a captured set: set TENSORFOLD_CUDA_KERNELS=native, or serve on one GPU",
                error.FlashNextDrafterRanksUnsupported => "--drafter on Flash Next CUDA runs on one GPU (--tp 1); serve without --tp or without --drafter",
                error.FlashNextDrafterSlideUnsupported => "--drafter and --slide cannot be combined on Flash Next CUDA; serve without one of them",
                error.FlashNextDrafterCapturedUnsupported => "--drafter on Flash Next CUDA runs with its own glue; unset TENSORFOLD_CUDA_KERNELS or serve without --drafter",
                error.FlashNextDrafterLoopUnsupported => "--drafter and --loop-adapter cannot be combined on Flash Next CUDA; serve without one of them",
                error.FlashNextDrafterBitsUnsupported => "--drafter-bits: Flash Next DFlash2 on CUDA loads published BF16 weights (pass --drafter-bits 0 or omit the flag)",
                error.UnsupportedDFlash2Target => "--drafter (DFlash2) on Flash Next CUDA requires Qwen4-35B-A3B (2048 hidden) with a dense BF16 embedding table and BF16 lm_head",
                error.NotDFlash2Config, error.BadDFlash2Config, error.UnsupportedDFlash2Config => "--drafter: expected a Qwen4-35B-A3B DFlash2DraftModel checkpoint (5 layers, 2048 hidden, 16q/2kv, block 8, 248320 vocab)",
                error.BadFlashNextKvPages, error.BadFlashNextPageTest, error.FlashNextPagesUnsupported, error.FlashNextCarveoutUnsupported, error.UnsupportedCheckpoint => explain(err),
                error.FlashNextShareOnRanks, error.FlashNextShareNeedsPages, error.FlashNextShareInPass, error.FlashNextSelectiveSnapshotsWithShare => explain(err),
                error.BadFlashNextStatePages, error.FlashNextStatePagesNeedKvPages, error.FlashNextStatePagesWithShare, error.PieceOverPage => explain(err),
                error.UnsupportedLearningFormat, error.TrainingOnCapturedGlue => explain(err),
                error.VisionWithoutTower => @import("engine_api").visionWords("this Flash Next checkpoint", err),
                else => null,
            };
        }

        /// A request or load this engine refuses, in words; null: none of its own.
        pub fn explain(err: anyerror) ?[]const u8 {
            return switch (err) {
                error.PromptTooLong => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
                error.OutOfDeviceMemory => "the GPU had no memory left for this request's caches: retry once another request ends",
                error.BadFlashNextKvPages, error.BadFlashNextPageTest => "TF_FLASHNEXT_KV_PAGES and _PAGE_TEST take positions a page, a multiple of 4",
                error.FlashNextPagesUnsupported => "TF_FLASHNEXT_KV_PAGES needs one rank, our own glue and no --slide: unset it",
                error.FlashNextCarveoutUnsupported => "TF_CUDA_CARVEOUT holds Flash Next's planes on one rank: unset it for --tp 2 or --tp 4",
                error.FlashNextShareOnRanks => "TF_KV_SHARE keeps Flash Next prompts as one GPU's pool pages: serve with --tp 1, or unset it",
                error.FlashNextShareNeedsPages => "TF_KV_SHARE keeps Flash Next prompts as pool pages: set TF_FLASHNEXT_KV_PAGES too (such as 256), or unset it",
                error.FlashNextShareInPass => "TF_KV_SHARE keeps Flash Next states at a pass's marks, not inside it: unset TF_FLASHNEXT_KEEP_INPASS or set it to 0",
                error.FlashNextSelectiveSnapshotsWithShare => "TF_QWEN4_MTP_RECOMPUTE_ON_RESUME uses copied snapshots, while TF_KV_SHARE keeps drafter rows in its page pool: unset TF_KV_SHARE or disable selective MTP retention",
                error.KeptStateMismatch => "the prompt store's kept state did not match where its plan resumed this prompt: retry the request",
                error.BadFlashNextStatePages => "TF_FLASHNEXT_STATE_PAGES takes 1 (states as pieces on pool pages) or 0",
                error.FlashNextStatePagesNeedKvPages => "TF_FLASHNEXT_STATE_PAGES puts pool lanes' states on pages: set TF_FLASHNEXT_KV_PAGES too",
                error.FlashNextStatePagesWithShare => "TF_KV_SHARE keeps each lane's states in its own buffer, not on pool pages: unset TF_FLASHNEXT_STATE_PAGES or TF_KV_SHARE",
                error.PieceOverPage => "TF_FLASHNEXT_STATE_PAGES: a page must hold a lane's largest piece (a layer's 3 MiB state); the log above names the smallest page that does",
                error.LogprobsWithDFlash2 => "logprobs are not supported with --drafter (DFlash2) on Flash Next CUDA: serve without logprobs or without --drafter",
                error.LogprobsWithPenalties => "logprobs are not supported with presence_penalty or frequency_penalty on Flash Next CUDA: send neither, or ask for no logprobs",
                error.UnsupportedCheckpoint => "the checkpoint differs from the supported Flash Next CUDA layout; the log names its config field",
                error.DecodeGraphWithDenseSplit => "TF_FLASHNEXT_DECODE_GRAPH is not qualified with the dense split: unset it or set TF_FLASHNEXT_SPLIT_DENSE=0",
                error.RankDisconnected, error.RankTimeout, error.RemoteRank, error.BadRankFrame => "a tensor-parallel rank failed; restart all ranks from the same checkpoint before retrying",
                else => @import("cuda_images.zig").NS(S).Vision.explain(err),
                error.PocketOfAnotherSize => "a lesson's pocket is wider than the layer's loaded one: restart the server on the folder",
                error.UnsupportedLearningFormat => "--slide requires the affine 4-bit group-32 single-rank Flash Next checkpoint",
                error.TrainingOnCapturedGlue => "--slide trains on Flash Next's own glue: serve it without TENSORFOLD_CUDA_KERNELS",
            };
        }

        test "Flash Next's load refusals are worded (ranks, pages, TF_KV_SHARE), and a request's words stay out of a load's" {
            const t = @import("std").testing;
            for ([_]anyerror{
                error.FlashNextRanksOverTwo,
                error.FlashNextRanksNeedModelopt,
                error.FlashNextRanksOnCapturedGlue,
                error.FlashNextDrafterRanksUnsupported,
                error.FlashNextDrafterSlideUnsupported,
                error.FlashNextDrafterCapturedUnsupported,
                error.FlashNextDrafterLoopUnsupported,
                error.FlashNextDrafterBitsUnsupported,
                error.UnsupportedDFlash2Target,
                error.NotDFlash2Config,
                error.BadDFlash2Config,
                error.UnsupportedDFlash2Config,
                error.FlashNextShareOnRanks,
                error.FlashNextShareNeedsPages,
                error.FlashNextShareInPass,
                error.FlashNextStatePagesWithShare,
                error.FlashNextSelectiveSnapshotsWithShare,
            }) |e|
                try t.expect(open(e) != null);
            try t.expectEqualStrings(explain(error.UnsupportedLearningFormat).?, open(error.UnsupportedLearningFormat).?);
            try t.expectEqualStrings(explain(error.FlashNextCarveoutUnsupported).?, open(error.FlashNextCarveoutUnsupported) orelse return error.TestUnexpectedResult);
            // generic errors other load paths raise at one GPU too, keep cuda.zig's words
            for ([_]anyerror{ error.UnsupportedQuantization, error.BadRank, error.OutOfDeviceMemory, error.PromptTooLong, error.KeptStateMismatch }) |e|
                try t.expect(open(e) == null);
            try t.expect(explain(error.KeptStateMismatch) != null);
        }
    };
}
