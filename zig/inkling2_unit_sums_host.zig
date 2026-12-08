//! Inkling 2 Mini's default reduction kernels are main's: source pins and dispatch witnesses; no Metal compiler or GPU.
const std = @import("std");
const t = std.testing;
const unit_sums = @import("src/families/inkling2/metal/unit_sums.zig");
const experts = @embedFile("src/families/inkling2/metal/experts.zig");
const forward = @embedFile("src/families/inkling2/metal/forward.zig");
const forward_visit = @embedFile("src/families/inkling2/metal/forward_visit.zig");
const forward_experts = @embedFile("src/families/inkling2/metal/forward_experts.zig");
const forward_attention = @embedFile("src/families/inkling2/metal/forward_attention.zig");
const glue = @embedFile("kernels/metal/inkling2/glue.metal");

fn pin(text: []const u8, expected: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    try t.expectEqualStrings(expected, &std.fmt.bytesToHex(digest, .lower));
}

fn once(text: []const u8, needle: []const u8) !void {
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, needle));
}

test "unit sums: the tensor-unit kernels load only on an M5-class GPU with the switch set" {
    try t.expect(!unit_sums.load(true, false)); // the default on an M5: main's kernels
    try t.expect(!unit_sums.load(false, false));
    try t.expect(!unit_sums.load(false, true)); // no tensor units: the switch changes nothing
    try t.expect(unit_sums.load(true, true));
    // one load site, behind the switch read with a default of off
    try once(experts, "loadUnits(device, src.experts_units)");
    try once(experts, "const opted = try @import(\"sys\").environment.read(bool, \"TF_INKLING2_UNIT_SUMS\", false);\n        if (unit_sums.load(device.tensorUnits(), opted)) try out.loadUnits(device, src.experts_units);");
}

test "unit sums: the default reduction kernels are main's bytes" {
    try pin(@embedFile("kernels/metal/inkling2/experts.metal"), "79bb9b60f587ff6efbc9caca266987b1bee27f8535783c467f37d98364bcd5ec");
    try pin(@embedFile("kernels/metal/inkling2/experts_grouped.metal"), "fa1f563bcc8c79a384184d014544c7177f876748b0ffe65f6ce916e106707b50");
    try pin(@embedFile("kernels/metal/inkling2/experts_mma.metal"), "308c81cecd104d24f544a2f4d9386794b922e57f88aac894491f76b976c10f97");
    try pin(@embedFile("kernels/metal/inkling2/dense_mma.metal"), "6d0b015dd66035efbd110ae4d8dd690ca677ed9c500a83837aee7269161b334a");
    try pin(@embedFile("kernels/metal/inkling2/dense_tiled.metal"), "cdddebd86d265d9a79fd93b80894266750ca267e7ffeb76c481e6e73ab03c3ee");
    try pin(@embedFile("kernels/metal/inkling2/glue_dense.metal"), "3b1538341e469d3fc1779a962205a32b69308f160c8b29d610f929fc2b46953d");
    const first = std.mem.indexOf(u8, glue, "kernel void tf_inkling2_logits(").?;
    try pin(glue[first .. std.mem.indexOfPos(u8, glue, first, "\n}\n").? + 3], "bd28b7be11ca40163838dc818f55b2ded86afbf635b80c57b9bb09c3be705994");
}

test "unit sums: without the loaded kernels every reduction takes main's launch" {
    // each tensor-unit launch sits behind the loaded pipelines, and its other branch is main's call
    try once(forward, "if (prompt and m.experts.units != null and t.dtype == .bf16 and (k == 2304 or k == 3072)) {");
    try once(forward, "            }\n            projectBf16(m, e, t, input, out, rows);\n        },");
    try once(forward, ".bf16 => |w| if (m.experts.units != null) {\n                try experts.logitsUnits(");
    try once(forward, "} else {\n                glue.logits(&m.glue, e, at(s.mlp_normed, final.logits_row * state.hidden * 2), r(w), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab);");
    try once(forward_visit, "if (prompt and m.experts.units != null) {");
    try once(forward_visit, "} else if (w.attn.wq == .affine4 or !projection.encodeMissingVisitProjections(");
    try once(forward_attention, "const tiled = prompt and m.attention.units and m.experts.units != null and layer0.window > 0 and !seg_meta[si].is_tree;");
    try once(forward_experts, "if (m.experts.units != null) {");
    try once(forward_experts, "} else if (m.experts.mma != null and rows >= experts.mma_rows) {");
    // and no tensor-unit launch stands outside those four guards
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, forward, "experts.units != null"));
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, forward, "Units("));
    try t.expectEqual(@as(usize, 0), std.mem.count(u8, forward_visit, "nits("));
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, forward_experts, "experts.units("));
}
