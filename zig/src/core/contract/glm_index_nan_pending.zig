//! TF_GLM_INDEX_NAN=1's two score kernels: launch records of their own, compiled resources not yet measured.
const std = @import("std");
const registry = @import("registry.zig");
/// The launch geometry is the default kernels' (same __launch_bounds__, same image); usage waits for an nvcc receipt.
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "glm_glue tf_glm_scores_nan", .symbol = "tf_glm_scores_nan", .image = "glm_glue", .threads = 128, .min_sm = 80 }, .usage = registry.none },
    .{ .launch = .{ .name = "glm_index tf_glm_index_scores_nan", .symbol = "tf_glm_index_scores_nan", .image = "glm_index", .threads = 256, .min_sm = 80 }, .usage = registry.none },
};

fn find(list: []const registry.CudaRecord, symbol: []const u8) ?registry.CudaRecord {
    for (list) |r| if (std.mem.eql(u8, r.launch.symbol, symbol)) return r;
    return null;
}

test "GLM index NaN mode: each alternate kernel has its own launch record beside the default's" {
    const t = std.testing;
    for (records) |r| {
        const original = r.launch.symbol[0 .. r.launch.symbol.len - "_nan".len];
        try t.expect(std.mem.endsWith(u8, r.launch.symbol, "_nan"));
        const d = find(&registry.cuda, original) orelse return error.TestUnexpectedResult;
        try t.expectEqualStrings(d.launch.image, r.launch.image);
        try t.expectEqual(d.launch.threads, r.launch.threads);
        try t.expectEqual(d.launch.dynamic, r.launch.dynamic);
        try t.expectEqual(d.launch.min_sm, r.launch.min_sm);
        try t.expect(!std.mem.eql(u8, d.launch.name, r.launch.name));
        try t.expect(find(&registry.cuda, r.launch.symbol) == null);
        try t.expect(find(&registry.cuda_pending, r.launch.symbol) != null);
        for (d.usage) |u| try t.expect(u.regs > 0);
    }
}

test "GLM index NaN mode: an unmeasured alternate kernel borrows no resources and cannot pass the compiled check" {
    const t = std.testing;
    for (records) |r| {
        try t.expect(std.meta.eql(registry.none, r.usage));
        for ([_]?@import("limits.zig").Nvcc{ null, .{ .major = 13, .minor = 0 }, .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 13, .minor = 4 } }) |release|
            try t.expect(std.meta.eql(registry.none, registry.usageFor(r, release)));
        var applicable: usize = 0;
        for (@import("limits.zig").sms, r.usage) |sm, u| {
            if (registry.targetDecision(r, sm, u) == .applicable) applicable += 1;
        }
        try t.expect(applicable > 0);
        try t.expectEqual(applicable, try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
