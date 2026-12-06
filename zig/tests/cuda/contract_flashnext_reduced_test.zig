//! Host registration, signed-zero controls and emitted CUDA fixture callbacks; no kernels execute here.
const std = @import("std");
const cuda = @import("cuda");
const flash = @import("flashnext");
const core = @import("core");
const reduced = @import("contract_flashnext_reduced.zig");
const utility = @import("contract_utility.zig");
const Writeback = @import("contract_flashnext_writeback.zig").Writeback;
const WbNorm = @import("contract_flashnext_wbnorm.zig").WbNorm;
const c = core.contract.spec;
const g = core.contract.gates;

test "sentinel registration includes four replacements and four missing-+0 shape controls" {
    const Fake = struct {
        fn function(out: *cuda.abi.Function, _: cuda.abi.Module, _: [*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = @ptrFromInt(1);
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
    };
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuModuleGetFunction = Fake.function;
    d.api.cuStreamSynchronize = Fake.sync;
    var glue: flash.Glue = undefined;
    glue.hc = .{ .d = &d, .handle = null };
    var set: reduced.Set = .{};
    defer set.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(std.testing.allocator);
    try set.add(.{ .d = &d, .gpa = std.testing.allocator, .ctx = undefined, .io = undefined }, .{ .d = &d, .handle = null }, glue.hc, &glue, &kernels);
    try std.testing.expectEqual(@as(usize, 8), kernels.items.len);
    var controls: usize = 0;
    for (kernels.items, 0..) |k, i| {
        try std.testing.expect(k.spec.replaces != null and k.vt.replaced != null);
        const shapes = try c.shapes(std.testing.allocator, k.spec);
        defer std.testing.allocator.free(shapes);
        try std.testing.expect(shapes.len > 0);
        for (shapes) |s| try std.testing.expectEqual(@as(usize, 0), s.k);
        for (kernels.items[0..i]) |earlier| try std.testing.expect(!std.mem.eql(u8, earlier.spec.name, k.spec.name));
        if (k.control) |at| {
            try std.testing.expectEqual(g.Gate.shapes, at);
            controls += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 4), controls);
}

test "sentinel sum oracles match the old two-slice +0 fixture and reject a missing addition" {
    const s: c.Shape = .{ .rows = 1, .n = 8, .k = 0 };
    var terms: [16]f32 = undefined;
    var f: [8]f32 = undefined;
    var b: [8]u16 = undefined;
    for ([_]g.Fill{ .random, .nonfinite, .stress }) |fill| {
        utility.ref.sumFill(&terms, s, fill, 17);
        for (&f, &b, 0..) |*fv, *bv, i| {
            fv.* = utility.ref.ordered(&terms, 8, 2, i);
            bv.* = c.toBf16(fv.*);
            try std.testing.expectEqual(@as(u32, @bitCast(fv.*)), @as(u32, @bitCast(utility.ref.ordered(&terms, 8, 0, i))));
        }
        try std.testing.expect(try utility.ref.sumCheck(std.testing.allocator, &terms, s, false, std.mem.sliceAsBytes(&f), fill == .nonfinite) == null);
        try std.testing.expect(try utility.ref.sumCheck(std.testing.allocator, &terms, s, true, std.mem.sliceAsBytes(&b), fill == .nonfinite) == null);
        f[0] = terms[0];
        b[0] = c.toBf16(terms[0]);
        try std.testing.expect(try utility.ref.sumCheck(std.testing.allocator, &terms, s, false, std.mem.sliceAsBytes(&f), false) != null);
        try std.testing.expect(try utility.ref.sumCheck(std.testing.allocator, &terms, s, true, std.mem.sliceAsBytes(&b), false) != null);
    }
}

// Taking the concrete vtables emits every prepare, launch, reference and replacement body in the host build.
export fn sentinelContractBodies(sum: *utility.Sum, wb: *Writeback, norm: *WbNorm) bool {
    const kernels = [_]g.Kernel{ sum.kernel(), wb.kernel(), norm.kernel() };
    for (kernels) |k| {
        if (!(k.vt.prepare(k.ctx, k.spec.served[0], .random, 17) catch return false)) return false;
        k.vt.run(k.ctx) catch return false;
        _ = k.vt.replaced.?(k.ctx) catch return false;
        _ = k.vt.check.?(k.ctx, .nonfinite) catch return false;
    }
    return true;
}
