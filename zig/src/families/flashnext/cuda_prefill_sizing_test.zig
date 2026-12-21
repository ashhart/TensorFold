//! Exercise both geometries without bringing Qwen4 into the default geometry's unfiltered suite.
const shapes = @import("cuda_shape.zig");

test {
    inline for (shapes.supported) |shape| {
        _ = @import("cuda_seq_bytes.zig").NS(shape);
        _ = @import("cuda_chunk.zig").NS(shape);
        _ = @import("cuda_sequence_completion_test.zig").NS(shape);
    }
    _ = @import("cuda_prefill_sizing.zig").Tests;
    _ = @import("cuda_prefill_profile.zig").Tests;
}

test "independent Qwen4 fixed-state expectations cover full and half-head partitions" {
    const testing = @import("std").testing;
    const qwen4 = @import("cuda_seq_bytes.zig").NS(shapes.qwen4_moe);

    try testing.expectEqual(@as(usize, 2_097_152), qwen4.stateBytes(.full));
    try testing.expectEqual(@as(usize, 62_914_560), qwen4.gdnStateBytes(.full, 0));
    try testing.expectEqual(@as(usize, 49_152), qwen4.convBytes(.full));
    try testing.expectEqual(@as(usize, 1_474_560), qwen4.gdnConvBytes(.full, 0));
    try testing.expectEqual(@as(usize, 147_456), qwen4.pleTailBytes());
    try testing.expectEqual(@as(usize, 64_536_576), qwen4.fixedTargetStateBytes(.full, 0));
    try testing.expectEqual(@as(usize, 2_146_304), qwen4.gdnLinearSlotBytes(.full, 1));
    try testing.expectEqual(@as(usize, 66_682_880), qwen4.fixedTargetStateBytes(.full, 1));
    try testing.expectEqual(@as(usize, 64_536_576), qwen4.fixedTargetStatePageRunBytes(.full));

    // The half-head figures validate the head-partition arithmetic; Qwen4 Flash Next currently admits tp=1 only.
    try testing.expectEqual(@as(usize, 1_048_576), qwen4.stateBytes(.half));
    try testing.expectEqual(@as(usize, 31_457_280), qwen4.gdnStateBytes(.half, 0));
    try testing.expectEqual(@as(usize, 24_576), qwen4.convBytes(.half));
    try testing.expectEqual(@as(usize, 737_280), qwen4.gdnConvBytes(.half, 0));
    try testing.expectEqual(@as(usize, 32_342_016), qwen4.fixedTargetStateBytes(.half, 0));
    try testing.expectEqual(@as(usize, 1_073_152), qwen4.gdnLinearSlotBytes(.half, 1));
    try testing.expectEqual(@as(usize, 33_415_168), qwen4.fixedTargetStateBytes(.half, 1));
    try testing.expectEqual(@as(usize, 32_342_016), qwen4.fixedTargetStatePageRunBytes(.half));
}

test "VMM mapped backing counts only committed extents, including a partial tail" {
    const arena = @import("cuda_kv_arena.zig");
    const mapped = [_]bool{ true, false, true, true };
    try @import("std").testing.expectEqual(@as(usize, 6), arena.mappedBytes(10, 4, &mapped));
}

test "context length and active chunk width scale independent components" {
    const testing = @import("std").testing;
    inline for (shapes.supported) |shape| {
        const seq = @import("cuda_seq_bytes.zig").NS(shape);
        const wt = @import("cuda_prompt_wt.zig").NS(shape);
        const heads = @import("cuda_heads.zig").NS(shape).Heads.full;
        const batch = @import("cuda_batch_state.zig").NS(shape);
        const scratch_sizes = @import("cuda_scratch_sizes.zig").NS(shape);
        const snapshots = @import("cuda_snap.zig").NS(shape);
        const mtp = @import("cuda_mtp_draft.zig").NS(shape).Draft;
        const dflash = @import("cuda_dflash2_state.zig").NS(shape);
        const df_cfg = @import("cuda_dflash2_config.zig");
        const contexts = [_]usize{ 512, 8192, wt.window };
        const widths = [_]usize{ 512, 4096, 16384 };
        const fixed = seq.fixedTargetStateBytes(heads, 0);
        const recurrent = seq.gdnStateBytes(heads, 0);
        const convolution = seq.gdnConvBytes(heads, 0);
        const ple = seq.pleTailBytes();
        try testing.expectEqual(fixed, recurrent + convolution + ple);

        var prior_attention: usize = 0;
        var prior_snapshot: usize = 0;
        var prior_mtp: usize = 0;
        var prior_mtp_at_width: usize = 0;
        for (contexts) |context| {
            try testing.expectEqual(fixed, seq.fixedTargetStateBytes(heads, 0));
            try testing.expectEqual(recurrent, seq.gdnStateBytes(heads, 0));
            try testing.expectEqual(convolution, seq.gdnConvBytes(heads, 0));
            try testing.expectEqual(ple, seq.pleTailBytes());
            const attention = seq.seqBytes(context, heads) - fixed;
            const prefix = snapshots.bytes(context, false, heads);
            const draft = mtp.bytes(context, 32, widths[0], heads);
            try testing.expect(attention > prior_attention);
            try testing.expect(prefix >= fixed and prefix - fixed > prior_snapshot);
            try testing.expect(draft > prior_mtp);
            prior_attention = attention;
            prior_snapshot = prefix - fixed;
            prior_mtp = draft;
        }

        const z: batch.Sizes = .{};
        var prior_scratch: usize = 0;
        var prior_activation: usize = 0;
        for (widths) |width| {
            const scratch = batch.Scratch.bytes(width, z);
            const activation = width * wt.low * 2;
            const draft = mtp.bytes(contexts[1], 32, width, heads);
            try testing.expect(scratch > prior_scratch);
            try testing.expect(activation > prior_activation);
            try testing.expect(draft > prior_mtp_at_width);
            prior_scratch = scratch;
            prior_activation = activation;
            prior_mtp_at_width = draft;
            // Fixed recurrent state is a per-stream allocation and remains independent of this pass width.
            try testing.expectEqual(fixed, seq.fixedTargetStateBytes(heads, 0));
        }
        const short_scores = scratch_sizes.scoreBytes(contexts[0], widths[0]);
        const long_scores = scratch_sizes.scoreBytes(contexts[2], widths[0]);
        try testing.expect(long_scores > short_scores);
        // Attention's block-score rows saturate at the kernel's att_rows bound, even as pass scratch grows.
        try testing.expectEqual(scratch_sizes.scoreBytes(contexts[2], widths[0]), scratch_sizes.scoreBytes(contexts[2], widths[2]));
        // DFlash2 lane accounting splits constant sliding KV rings from chunk-width-dependent tap staging.
        const ring = dflash.ringBytes();
        try testing.expect(dflash.tapRows(widths[2]) > dflash.tapRows(widths[0]));
        try testing.expectEqual(ring + dflash.tapRows(widths[2]) * dflash.tap_row_bytes, dflash.laneBytes(widths[2]));
        const hctx = dflash.absorb_rows * df_cfg.hidden * 2;
        const ck = dflash.absorb_rows * df_cfg.kv_width * 2;
        const cv = dflash.absorb_rows * df_cfg.kv_width * 2;
        try testing.expectEqual(hctx, dflash.scratchSize("hctx"));
        try testing.expectEqual(ck, dflash.scratchSize("ck"));
        try testing.expectEqual(cv, dflash.scratchSize("cv"));
        const absorption = dflash.absorptionScratchBytes();
        try testing.expectEqual(ck + cv, absorption);
        try testing.expect(dflash.scratchBytes() > absorption);
    }
}
