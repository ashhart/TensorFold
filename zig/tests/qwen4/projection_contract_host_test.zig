//! Registration and fixture sensitivity checks compile the real CUDA hooks without executing device code.
const std = @import("std");
const core = @import("core");
const tiles = @import("../cuda/contract_qwen4_projection_tiles.zig");
const copies = @import("../cuda/contract_qwen4_projection_copy.zig");
const author_tiles = @import("../cuda/contract_projection_tiles.zig");
const t = std.testing;
test "Qwen4 projection contract: the fourth contributor commit collects all forced tiles and controls" {
    const C = @import("cuda");
    const api = core.weight_only_cuda_adapter(core.weight_only, C);
    var kernels: api.Kernels = .{
        .module = undefined,
        .controls = true,
        .fast_enabled = true,
        .f16_count = api.f16_names.len,
        .wide_count = api.wide_names.len,
        .wide4_count = api.wide4_names.len,
        .split_count = api.split_names.len,
    };
    var cases: [author_tiles.count]author_tiles.Case = undefined;
    var list: std.ArrayList(core.contract.gates.Kernel) = .empty;
    defer list.deinit(t.allocator);
    try author_tiles.collect(t.allocator, .{ .d = undefined, .ctx = undefined, .gpa = t.allocator, .io = t.io }, undefined, &kernels, &cases, &list);
    try t.expectEqual(@as(usize, 40), list.items.len);
    for (list.items, 0..) |kernel, index| {
        try t.expectStringStartsWith(kernel.spec.name, "cuda projection tile ");
        try t.expectEqualStrings("tf_qwen4_projection", kernel.spec.replaces.?);
        try t.expect(kernel.vt.replaced != null);
        try t.expectEqual(@as(usize, 3), kernel.spec.served.len);
        if (index % 2 == 0) try t.expect(kernel.control == null) else try t.expectEqual(core.contract.gates.Gate.shapes, kernel.control.?);
    }
}
test "Qwen4 projection contract: every changed symbol has a replacement and sensitive controls" {
    try t.expectEqual(@as(usize, 23), tiles.symbols.len);
    try t.expectEqual(@as(usize, 105), tiles.count);
    try t.expectEqual(@as(usize, 40), author_tiles.count);
    var normal: usize = 0;
    var controls: usize = 0;
    for (tiles.indices) |index| for (std.enums.values(core.weight_only_contract.Control)) |control| {
        var case: tiles.Case = .{ .rig = undefined, .kernels = undefined, .index = index, .control = control };
        const kernel = case.kernel();
        try t.expect(std.mem.indexOf(u8, kernel.spec.name, tiles.symbols[index]) != null);
        try t.expect(kernel.spec.replaces != null and kernel.vt.replaced != null);
        try t.expect(kernel.vt.simulate != null and kernel.spec.accum == .f32);
        try t.expect(kernel.vt.check != null and kernel.vt.release != null);
        if (control == .production) normal += 1 else controls += 1;
    };
    for ([_]bool{ false, true }) |pack| for ([_]bool{ false, true }) |control| {
        var copy: copies.Copy = .{ .rig = undefined, .f = undefined, .pack = pack, .control = control };
        const kernel = copy.kernel();
        try t.expect(kernel.vt.replaced != null and kernel.vt.check != null);
        try t.expectEqual(core.contract.spec.Accum.none, kernel.spec.accum);
        if (control) controls += 1 else normal += 1;
    };
    try t.expectEqual(@as(usize, 23), normal);
    try t.expectEqual(@as(usize, 86), controls);
    for (tiles.symbols) |symbol| {
        var found: usize = 0;
        for (core.contract.registry.all_cuda) |r| if (std.mem.eql(u8, symbol, r.launch.symbol)) {
            found += 1;
            try t.expectEqualStrings("qwen4_projection", r.launch.image);
            try t.expect(r.usage[4].regs > 0 and r.later_pending);
        };
        try t.expectEqual(@as(usize, 1), found);
    }
}
test "Qwen4 projection contract: stress and nonfinite fixtures contain the precision counterexamples" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]core.weight_only.Format{ .bf16, .f16 }) |format| {
        const p: core.weight_only.Params = .{ .rows = 8, .n = 3, .k = 512, .format = format, .group = 64, .scale_kind = .bf16 };
        const f = try core.weight_only_contract.Fixture.init(a, p, core.contract.gates.Fill.stress, 7612);
        var want: [24]f64 = undefined;
        var mag: [24]f64 = undefined;
        f.reference(&want, &mag);
        try t.expectEqual(@as(f64, 512), want[0]);
        const nonfinite = try core.weight_only_contract.Fixture.init(a, p, core.contract.gates.Fill.nonfinite, 7612);
        nonfinite.reference(&want, &mag);
        try t.expect(!std.math.isFinite(want[0]));
        try t.expect(std.math.isFinite(want[want.len - 1]));
    }
}
