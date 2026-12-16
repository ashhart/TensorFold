//! qk's one-row options at a recording Metal boundary: off, the shared pipeline's text and cache entry are unchanged.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");
const qk = @import("src/core/qk_projection.zig");
const a = std.testing.allocator;
const t = std.testing;

test "qwen27 quant: qk's shared source is unchanged and one-row options only prepend their defines" {
    const plain = try qk.source(a, 4, 8, false, 0);
    defer a.free(plain);
    const want = try std.fmt.allocPrint(a, "#define TF_SK 4\n#define TF_ROWS 8\n{s}", .{ks.core_qk});
    defer a.free(want);
    try t.expectEqualStrings(want, plain);
    const both = try qk.source(a, 4, 8, true, 40);
    defer a.free(both);
    try t.expect(std.mem.startsWith(u8, both, "#define TF_SK 4\n#define TF_ROWS 8\n#define TF_QK_COMPACT 1\n#define TF_QK_GROUPS 40\n"));
    try t.expect(std.mem.endsWith(u8, both, ks.core_qk));
}

test "qwen27 quant: qk's one-row options reuse the shared pipeline when off and compile one each when on" {
    var r: mtl.Record = .{};
    var q = qk.Pipelines.init(a, r.device());
    defer q.deinit();
    const shared = try q.get(4, 8);
    try t.expectEqual(shared.id, (try q.specialized(4, 8, 0, 40)).id);
    try t.expectEqual((try q.get(1, 8)).id, (try q.specialized(1, 8, 1, 0)).id); // one slice has nothing to compact
    const libraries = r.libraries;
    const compact = try q.specialized(4, 8, 1, 40);
    const fixed = try q.specialized(4, 8, 2, 40);
    try t.expect(compact.id != shared.id and fixed.id != shared.id and fixed.id != compact.id);
    try t.expectEqual(compact.id, (try q.specialized(4, 8, 1, 40)).id);
    try t.expectEqual(libraries + 2, r.libraries);
}
