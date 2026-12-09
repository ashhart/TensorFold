//! TF_GLM_INDEX_NAN=1's two score kernels: 5-SM nvcc 13.0.88 resources; later compilers stay pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub const records = [_]registry.CudaRecord{
    .{
        .launch = .{ .name = "glm_glue tf_glm_scores_nan", .symbol = "tf_glm_scores_nan", .image = "glm_glue", .threads = 128, .min_sm = 80 },
        .usage = .{ .{ .regs = 126, .static = 32768, .bound = 128 }, .{ .regs = 131, .static = 32768, .bound = 128 }, .{ .regs = 131, .static = 32768, .bound = 128 }, .{ .regs = 156, .static = 32768, .bound = 128 }, .{ .regs = 156, .static = 32768, .bound = 128 } },
        .later_pending = true,
    },
    .{
        .launch = .{ .name = "glm_index tf_glm_index_scores_nan", .symbol = "tf_glm_index_scores_nan", .image = "glm_index", .threads = 256, .min_sm = 80 },
        .usage = .{ .{ .regs = 128, .static = 32768, .bound = 256 }, .{ .regs = 128, .static = 32768, .bound = 256 }, .{ .regs = 128, .static = 32768, .bound = 256 }, .{ .regs = 125, .static = 32768, .bound = 256 }, .{ .regs = 125, .static = 32768, .bound = 256 } },
        .later_pending = true,
    },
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

test "GLM index NaN mode: nvcc 13.0 records fit every served SM while later compilers stay pending" {
    const t = std.testing;
    for (records) |r| {
        for (r.usage) |u| try t.expect(u.regs > 0);
        try t.expectEqualDeep(r.usage, registry.usageFor(r, null));
        try t.expectEqualDeep(r.usage, registry.usageFor(r, .{ .major = 13, .minor = 0 }));
        for ([_]limits.Nvcc{ .{ .major = 13, .minor = 2 }, .{ .major = 13, .minor = 3 }, .{ .major = 13, .minor = 4 } }) |release|
            try t.expect(std.meta.eql(registry.none, registry.usageFor(r, release)));
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, false));
    }
}
