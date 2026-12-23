//! Reviewed lane/decode serving bytes and calls; changing them needs a reviewed implementation and receipt.
const std = @import("std");
fn hash(bytes: []const u8) [64]u8 {
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
    return std.fmt.bytesToHex(h, .lower);
}
test "dense serving: owned CUDA images retain their reviewed lane and decode bytes" {
    // #6277: warp-major plan_wm kernels; invalid expert IDs skipped as plan_kernel skips them
    try std.testing.expectEqualStrings("71f363d91179ba067448f01980575686d1a0a00ae1c0ad51ba1c43a8c64b41ac", &hash(@embedFile("kernels/cuda/experts.cu")));
    try std.testing.expectEqualStrings("578e9a607f678f0547aaeb312d18252ea0608bad7fe71bb2d5241d28adf31bac", &hash(@embedFile("kernels/cuda/experts_pack.cu")));
    try std.testing.expectEqualStrings("5f325dc6d8134624b30b5e99c5764f75beb3c344b5f949d38bfaa41bc8dfe5dc", &hash(@embedFile("kernels/cuda/experts_prefill.cu")));
    try std.testing.expectEqualStrings("e5ef9dcce75c478e59e476d2fa8747baee2317bd283b0756f125ea050dad9228", &hash(@embedFile("kernels/cuda/gdn.cu")));
    // #6939 step 3: the factored group update now comes from common/affine_group.cuh; SASS identical on sm_80-121
    try std.testing.expectEqualStrings("a01ad5648c9b3a548bebeccc76496c058a3a191f65a830b256cbcd956da1db76", &hash(@embedFile("kernels/cuda/lane_gemv.cu")));
    // #2239 head-64 Qwen3-ASR attention; #3790 GLM reuses it; #5309 split passes; #6036 cooperative kernel; SASS kept
    try std.testing.expectEqualStrings("f8b8c2ab1de28a01255f43c4afb57594bd4b43ee6bb116096e015cc97a299954", &hash(@embedFile("kernels/cuda/prefill_attention.cu")));
    // #6939 step 3: the factored group update now comes from common/affine_group.cuh; SASS identical on sm_80-121
    const group = @embedFile("kernels/cuda/qmm_group.cu");
    try std.testing.expectEqualStrings("10295ccb906cb252bf774257ed165c5dc3be6ada1c46ca612676301562f057ba", &hash(group[0..16054]));
    try std.testing.expectEqualStrings("693a4536c84bb047e6fc566f1e901667285fee7eaf31e52c6e30ddee70223198", &hash(group));
    // #2825 hoists copy addresses before the K loop; #5763: two CTAs for the 2x4 two-stage instance only
    try std.testing.expectEqualStrings("1d2ba21f6340872568ed78ec99de6a1437b31c13a2d85cbe1f6b0421173165eb", &hash(@embedFile("kernels/cuda/qmm_prefill.cu")));
    // #2620: gdn_pre, conv_commit, gdn_chain in qwen35_gdn.cuh, main's and _table; KIA14; #4706 PDL; #6161 wide merge
    try std.testing.expectEqualStrings("9dec545d6ed6303bff3e6e1876346bc05b32d3916fdc556a236072127e227d6b", &hash(@embedFile("kernels/cuda/qwen35.cu")));
    // #2620's bytes: the state table entries, forward_states (SEG_STATES) and log_row_at; main's SASS unchanged
    try std.testing.expectEqualStrings("1c46adf3c9d7bb35336bb039143adfd6ad5b91e7cc0cd3332589ab51fe6f7c68", &hash(@embedFile("kernels/cuda/qwen35.cuh")));
    // opt-in DSpine (#2633) and LiLiCorr (#5102) draft kernels; default serving unchanged (GB10 sm_121 verified)
    try std.testing.expectEqualStrings("d86063ba629d0ee545af7e15f689ee6e622fd851e6e331d5e0a1da35e5b7ec10", &hash(@embedFile("kernels/cuda/qwen35_draft.cu")));
    // #2620: apply, apply_pend and conv moved to qwen35_keep_state.cuh, included as main's and as _table copies
    try std.testing.expectEqualStrings("1bc333fa8b46407b25e0e100add5f015b77db6ba4e2036bd2627399cd1fcd2fd", &hash(@embedFile("kernels/cuda/qwen35_keep.cu")));
    try std.testing.expectEqualStrings("d1a379a98cf7504a7ed3b3f2d24c8ab6a39fe5511bcded6449e598ce5c3c79e7", &hash(@embedFile("kernels/cuda/scan_rows.cu")));
}
test "dense serving: owned launches and projections retain their reviewed argument sequence" {
    const source = @embedFile("src/families/qwen3_5/cuda_engine.zig") ++
        @embedFile("src/families/qwen3_5/cuda_engine_launch.zig") ++
        @embedFile("src/families/qwen3_5/cuda_scan.zig") ++
        @embedFile("src/families/qwen3_5/cuda_forward.zig");
    const prefixes = [_][]const u8{ "try e.run(e.fns.", "try e.runPdl(e.fns.", "try e.run(scan,", "try e.proj(", "try e.norm(", "try mhc." };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    var at: usize = 0;
    while (true) {
        var start: ?usize = null;
        for (prefixes) |prefix| if (std.mem.indexOfPos(u8, source, at, prefix)) |candidate| {
            if (start) |previous| {
                if (candidate < previous) start = candidate;
            } else start = candidate;
        };
        const call_start = start orelse break;
        const rest = source[call_start..];
        const end = std.mem.indexOfScalar(u8, rest, ';') orelse return error.BadSource;
        const call = rest[0 .. end + 1];
        at = call_start + end + 1;
        for (call) |c| if (!std.ascii.isWhitespace(c)) {
            try out.append(std.testing.allocator, c);
        };
    }
    // The scan, MTP tap, TF_QWEN_PDL glue, norm and mHC launches; #2620: gdn_pre/conv_commit/scans pick _table copies
    try std.testing.expectEqualStrings("05815c58fe1f9d88a0eb4c97468362968efad149a62835a6fd83785290073097", &hash(out.items));
}
