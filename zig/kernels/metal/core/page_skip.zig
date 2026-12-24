//! Page skipping's Metal text: main's dense attention, the skip's kernels, then the dense split and merge gated.
const se = @import("source_edit.zig");
const edit = se.edit;
const dense = @embedFile("shared_attention.metal");

/// The dense split, reading only the pages due in `pass`, into the slots the dense split writes them to.
const split = blk: {
    var s: []const u8 = se.between(dense, "[[kernel]] void tf_shared_lane_attention_split(", "\n// One query head and row:");
    s = edit(s, "[[kernel]] void tf_shared_lane_attention_split", "[[kernel, max_total_threads_per_threadgroup(32)]] void tf_page_skip_split", 1);
    s = edit(s, "device float* part [[buffer(5)]], uint lane", "device float* part [[buffer(5)]], const device uint* mark [[buffer(6)]],\n    const device uint* refused [[buffer(7)]], constant uint& pass [[buffer(8)]], uint lane", 1);
    s = edit(s, "chunk >= chunks) return;\n", "chunk >= chunks) return;\n  if (!tf_page_due(mark, refused, pass, row, kh, chunk, chunks)) return;\n", 1);
    break :blk s;
};

/// The dense merge over every page, for the query heads whose outputs the certified merge refused.
const rest = blk: {
    var s: []const u8 = se.between(dense, "[[kernel]] void tf_shared_lane_attention_merge(", "\n// Ordinary one-sequence decode");
    s = edit(s, "[[kernel]] void tf_shared_lane_attention_merge", "[[kernel, max_total_threads_per_threadgroup(32)]] void tf_page_skip_rest", 1);
    s = edit(s, "device TF_OUT* O [[buffer(2)]],\n", "device TF_OUT* O [[buffer(2)]], const device uint* refused [[buffer(3)]],\n", 1);
    s = edit(s, "row >= args.rows) return;\n", "row >= args.rows || refused[(size_t)row * TF_QH + head] == 0) return;\n", 1);
    break :blk s;
};

pub const source = dense ++ "\n" ++ @embedFile("page_skip_attention.metal") ++ "\n" ++ split ++ "\n" ++ rest;
