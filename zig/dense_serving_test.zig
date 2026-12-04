//! Reviewed lane/decode serving bytes and calls; changing them needs a reviewed implementation and receipt.
const std = @import("std");
fn hash(bytes: []const u8) [64]u8 {
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
    return std.fmt.bytesToHex(h, .lower);
}
test "dense serving: owned CUDA images retain their reviewed lane and decode bytes" {
    try std.testing.expectEqualStrings("adc0f015f08b49e65df25fe17ef2489dd924d8ba6cfccd1f008be5cd1edbd464", &hash(@embedFile("kernels/cuda/experts.cu")));
    try std.testing.expectEqualStrings("578e9a607f678f0547aaeb312d18252ea0608bad7fe71bb2d5241d28adf31bac", &hash(@embedFile("kernels/cuda/experts_pack.cu")));
    try std.testing.expectEqualStrings("5f325dc6d8134624b30b5e99c5764f75beb3c344b5f949d38bfaa41bc8dfe5dc", &hash(@embedFile("kernels/cuda/experts_prefill.cu")));
    try std.testing.expectEqualStrings("e5ef9dcce75c478e59e476d2fa8747baee2317bd283b0756f125ea050dad9228", &hash(@embedFile("kernels/cuda/gdn.cu")));
    try std.testing.expectEqualStrings("dba5aae94115571ed48933d80f646fff31b2a7da226569867c74a1dc061d2ca2", &hash(@embedFile("kernels/cuda/lane_gemv.cu")));
    // #2239 adds head-64 attention for Qwen3-ASR; #3790 reuses it for GLM; existing instances keep their SASS
    try std.testing.expectEqualStrings("9d9faedafd8e06afd667839a187118b6b220c794c2948532f0a849f901627a23", &hash(@embedFile("kernels/cuda/prefill_attention.cu")));
    const group = @embedFile("kernels/cuda/qmm_group.cu");
    try std.testing.expectEqualStrings("ceff4ee13e97b5aa93cbe7a1edc9a524c78aaa145dd1e5c82dcb05a3011aae23", &hash(group[0..16095]));
    try std.testing.expectEqualStrings("8780fd710be3ce2f04e53fa1e69eb062809d3bec6391d9bd49983d0588e374d0", &hash(group));
    // #2825 hoists copy addresses before the K loop; copy order and math match prefill_kernel.
    try std.testing.expectEqualStrings("e3724114b87cae6f6f761b2f86357f05b1693d84a0233e4d58ce46349fa853f6", &hash(@embedFile("kernels/cuda/qmm_prefill.cu")));
    // #2620: state kernels in qwen35_gdn.cuh/qwen35_slots.cuh, main's and _table; KIA14 all_rows; #4706 TF_QWEN_PDL
    try std.testing.expectEqualStrings("bc3361568b0526ab79ad432a837c83645936c761ea19a4284609fdacd827ec5e", &hash(@embedFile("kernels/cuda/qwen35.cu")));
    // #2620's bytes: the state table entries, forward_states (SEG_STATES) and log_row_at; main's SASS unchanged
    try std.testing.expectEqualStrings("1c46adf3c9d7bb35336bb039143adfd6ad5b91e7cc0cd3332589ab51fe6f7c68", &hash(@embedFile("kernels/cuda/qwen35.cuh")));
    // 67711a6aa7's bytes: the opt-in DSpine draft kernels (#2633); default serving unchanged
    try std.testing.expectEqualStrings("df06cb0ef07d12ca2296f7d1691678d0649a148f4abcbb3cb69f0d839e45295c", &hash(@embedFile("kernels/cuda/qwen35_draft.cu")));
    // #2620: apply, apply_pend and conv moved to qwen35_keep_state.cuh, included as main's and as _table copies
    try std.testing.expectEqualStrings("1bc333fa8b46407b25e0e100add5f015b77db6ba4e2036bd2627399cd1fcd2fd", &hash(@embedFile("kernels/cuda/qwen35_keep.cu")));
    try std.testing.expectEqualStrings("d1a379a98cf7504a7ed3b3f2d24c8ab6a39fe5511bcded6449e598ce5c3c79e7", &hash(@embedFile("kernels/cuda/scan_rows.cu")));
}
test "dense serving: owned launches and projections retain their reviewed argument sequence" {
    const source = @embedFile("src/families/qwen3_5/cuda_engine.zig") ++
        @embedFile("src/families/qwen3_5/cuda_scan.zig") ++
        @embedFile("src/families/qwen3_5/cuda_forward.zig");
    const prefixes = [_][]const u8{ "try e.run(e.fns.", "try e.run(scan,", "try e.proj(", "try e.norm(" };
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
    // #2620: gdn_pre and conv_commit pick _table under shape.table, same arguments; main's delta scan; #4706 PDL glue
    try std.testing.expectEqualStrings("9cb172d1b51e97f8a716686b0f2b67923ce1dd580644609f2f03657c15ba05f9", &hash(out.items));
}
