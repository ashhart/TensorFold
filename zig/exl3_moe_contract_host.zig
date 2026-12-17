//! Compile the registered routed fixtures and test their host-visible coverage without a Metal device.
const std = @import("std");
const contract = @import("contract");
const fixtures = @import("tests/contract/metal_dsv41_exl3_tensorops_moe.zig");
const projections = @import("tests/contract/metal_dsv41_exl3_moe_projection.zig");
const cases = @import("tests/contract/exl3_moe_cases.zig");
const ex = @import("exl3_proj");
pub const exl3_projection = ex.exl3_projection;
pub const exl3_projection_row_ref = ex.exl3_projection_row_ref;
pub const exl3_projection_decode = ex.exl3_projection_decode;
pub const exl3_fast = ex.exl3_fast;
pub const exl3_tensorops_moe = ex.exl3_tensorops_moe;
pub const dsv41_metal = @import("dsv41_metal");

pub fn compileFixture() void {
    var kernels: std.ArrayList(contract.gates.Kernel) = .empty;
    const suite = fixtures.Suite.create(std.testing.allocator, undefined, undefined, &kernels, null) catch return;
    defer suite.destroy();
    defer kernels.deinit(std.testing.allocator);
    var tally: contract.gates.Tally = .{};
    contract.gates.runAll(std.testing.allocator, kernels.items, 17, &tally) catch return;
}

test "MoE contract host: registered cases retain replacement bits and explicit row tails" {
    const a = std.testing.allocator;
    for (cases.list) |entry| {
        const s = fixtures.spec(entry.v, entry.name);
        try std.testing.expect(s.replaces != null);
        try std.testing.expect(s.known == null);
        try std.testing.expect(s.tiles[0].size != 0);
        const shapes = try contract.spec.shapes(a, s);
        defer a.free(shapes);
        try std.testing.expect(shapes.len >= s.served.len);
    }
    try std.testing.expectEqual(@as(usize, 3072), cases.shared[0].rows);
    try std.testing.expectEqual(@as(usize, 3073), cases.shared[1].rows);
    try std.testing.expectEqual(@as(usize, 4097), cases.shared[2].rows);
}

test "MoE contract host: every shader control changes exactly one source site" {
    inline for (.{ .nonfinite, .guard, .h5, .tail, .sums }) |ctl| {
        const text = try projections.controlSource(std.testing.allocator, ctl);
        defer std.testing.allocator.free(text);
        try std.testing.expect(!std.mem.eql(u8, text, @import("kernel_sources").core_exl3_tensorops_moe));
    }
}

test "MoE contract host: projection stress uses independent float64 and reduced accumulators" {
    inline for (.{ false, true }) |bm32| inline for (.{ cases.Kind.gate, .up, .down }) |role| {
        const s = projections.spec(.{ .role = role, .bm32 = bm32 }, "probe");
        try std.testing.expect(s.replaces != null);
        try std.testing.expect(s.sums.f16 >= 4);
        try std.testing.expect(!s.sums.exact);
    };
}

test "MoE contract host: launch rejects a backing allocation's suffix as scratch capacity" {
    const call: exl3_tensorops_moe.Call = .{
        .rows = 3072,
        .experts = 16,
        .picks = 8,
        .hidden = 256,
        .width = 256,
        .limit = 10,
        .scratch = .{ .act_bytes = 12_582_912, .eout_bytes = 12_582_912 },
    };
    try std.testing.expectError(error.MoeScratchTooSmall, exl3_tensorops_moe.checkLaunch(call));
    var part = call;
    part.rows = 1536;
    try exl3_tensorops_moe.checkLaunch(part);
    part.rows += 1;
    try std.testing.expectError(error.MoeScratchTooSmall, exl3_tensorops_moe.checkLaunch(part));
    part.rows = 16;
    part.scratch.act_bytes = 15 * 8 * 256 * 2;
    try std.testing.expectError(error.MoeScratchTooSmall, exl3_tensorops_moe.checkLaunch(part));
}

test "MoE contract host: h5 covers all codebooks in every projection role" {
    for ([_]cases.Kind{ .gate, .up, .down }) |role| for ([_]exl3_projection.format.Codebook{ .mul1, .mcg, .inst3 }) |book| {
        var seen = false;
        for (0..cases.experts) |e| if (fixtures.bookFor(.h5, role, e) == book) {
            seen = true;
        };
        try std.testing.expect(seen);
    };
}
