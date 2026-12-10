//! Tree-verify Metal QSA kernels (keeps metal_attention_source.source byte-identical for control tests).
const std = @import("std");
const edit = @import("../flashnext/geometry_source.zig");
const qsa = @import("cuda_attention.zig");
const base_src = @import("metal_attention_source.zig");

const root = "../../../kernels/metal/flashnext/";
const select_file = @embedFile(root ++ "q4_idx_select_4092b8bd389cc7ed.metal");
const parts_file = @embedFile(root ++ "q4_attn_parts_f6b4ffe8e2609998.metal");
const select_old = "custom_kernel_q4_idx_select_4092b8bd389cc7ed_float_int32_t_int32_t_int32_t";
const parts_old = "custom_kernel_q4_attn_parts_f6b4ffe8e2609998_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_float_float";

fn integer(a: std.mem.Allocator, text: []const u8, name: []const u8, old: usize, new: usize) ![]u8 {
    return edit.once(a, text, try std.fmt.allocPrint(a, "constexpr int {s} = {d};", .{ name, old }), try std.fmt.allocPrint(a, "constexpr int {s} = {d};", .{ name, new }));
}

/// Separate Metal source for tree-verify QSA selection and parts, sharing the decode kernel's arithmetic.
pub fn treeSource(a: std.mem.Allocator, g: qsa.Geometry) ![]u8 {
    try base_src.validate(g);
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();

    var body3 = try edit.once(mem, try edit.reservedFunction(mem, select_file, select_old, "[[kernel]]", 1024), select_old, "qwen4_idx_select_tree");
    body3 = try integer(mem, body3, "TOP", 512, g.top);
    // One IDS row width in source, dispatch and allocation; tree_window.fits keeps every admitted row inside it.
    body3 = try integer(mem, body3, "KW", 2051, try g.ids());
    const select_edits = [_][2][]const u8{
        .{ "j < 4;", "j < RATIO;" },
        .{ "keys[out * 4 + j] = 4 * (cid[i]) + j;", "keys[out * RATIO + j] = RATIO * (cid[i]) + j;" },
        .{ "keys[out * 4 + j] = 4 * (i) + j;", "keys[out * RATIO + j] = RATIO * (i) + j;" },
        .{ "int k = 4 * nb;", "int k = RATIO * nb;" },
        .{ "keys[4 * TOP + (k - 4 * nb)]", "keys[RATIO * TOP + (k - RATIO * nb)]" },
    };
    body3 = try std.mem.replaceOwned(u8, mem, body3, select_edits[0][0], select_edits[0][1]);
    for (select_edits[1..]) |e| body3 = try edit.once(mem, body3, e[0], e[1]);
    body3 = try edit.once(mem, body3, "device int32_t* KEYS [[buffer(4)]],", "device int32_t* KEYS [[buffer(4)]],\n  const constant int* TREE [[buffer(5)]],");
    body3 = try edit.once(
        mem,
        body3,
        "  if (t == 0)\n    for (int k = RATIO * nb; k < ends; k++) keys[RATIO * TOP + (k - RATIO * nb)] = k;",
        "  if (t == 0) {\n    int out_k = RATIO * TOP;\n    for (int k = RATIO * nb; k < ends; k++) keys[out_k++] = k;\n    const int depth = TREE[r * 18 + 1];\n    for (int d = 0; d <= depth; d++) keys[out_k++] = ends + TREE[r * 18 + 2 + d];\n  }",
    );

    var body4 = try edit.once(mem, try edit.reservedFunction(mem, parts_file, parts_old, "[[kernel]]", 256), parts_old, "qwen4_attn_parts_tree");
    body4 = try integer(mem, body4, "H", 24, g.heads);
    body4 = try integer(mem, body4, "KVH", 2, g.kv);
    body4 = try edit.once(mem, body4, "Kc + size_t(kvh) * cap * D + lane * PER", "Kc + size_t(kvh) * D + lane * PER");
    body4 = try edit.once(mem, body4, "Vc + size_t(kvh) * cap * D + lane * PER", "Vc + size_t(kvh) * D + lane * PER");
    body4 = try edit.once(mem, body4, "size_t(sparse ? ids[j] : j) * D", "size_t(sparse ? ids[j] : j) * KVH * D");
    body4 = try edit.once(mem, body4, "  const size_t cap = size_t(Kc_shape[2]);\n", "");
    body4 = try edit.once(mem, body4, "device float* PM [[buffer(10)]],", "device float* PM [[buffer(10)]],\n  const constant uint* TREE_MASK [[buffer(11)]],");
    // A row walks its ancestors as logical keys start, start + 1, ..., so partitions and sums match a plain decode.
    body4 = try edit.once(
        mem,
        body4,
        "  const int n = NK[r];\n",
        "  const int t_start = int(TREE_MASK[0]);\n  const uint t_mask = TREE_MASK[1 + r];\n  const int n = SPARSE[r] != 0 ? NK[r] : t_start + int(popcount(t_mask));\n",
    );
    body4 = try edit.once(
        mem,
        body4,
        "const size_t key = size_t(sparse ? ids[j] : j) * KVH * D;",
        "int jp = j;\n    if (!sparse && j >= t_start) {\n      uint mm = t_mask;\n      for (int s = j - t_start; s > 0; --s) mm &= mm - 1u;\n      jp = t_start + int(ctz(mm));\n    }\n    const size_t key = size_t(sparse ? ids[j] : jp) * KVH * D;",
    );

    return std.mem.concat(a, u8, &.{
        "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n",
        try std.fmt.allocPrint(mem, "constant constexpr int RATIO = {d};\n", .{g.ratio}),
        try edit.function(select_file, "inline uint tf_key("),
        "\n",
        try edit.function(select_file, "inline void cut_bin("),
        "\n",
        body3,
        "\n",
        body4,
    });
}
