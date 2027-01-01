//! Prove the contract's stress, edge and nonfinite fixtures on CPU allocations, without executing any kernel.
const std = @import("std");
const t = @import("trial.zig");
const c = t.c;
const nc = @import("nemochonk_ops");
const expect = std.testing.expect;
const a = std.testing.allocator;

fn fixture(comptime cases: anytype) !void {
    const r = nc.testing.runtime();
    var rig: t.Rig = .{ .a = a, .r = &r, .s = .{ .r = &r, .handle = null } };
    defer rig.deinit();
    const unused: nc.Ops = undefined;
    var suite: t.Suite = .{ .rig = &rig, .ops = &unused, .full = true };
    try cases(&suite);
    try std.testing.expectEqual(1, suite.aliases);
}

pub fn validate(trial: anytype, spec: c.Spec, seed: u64) !void {
    errdefer std.debug.print("NemoChonk contract input failed: {s}\n", .{spec.name});
    var shape = spec.served[0];
    if (trial.alias) {
        try expect(try trial.prepare(shape, .random, seed));
        const ptr = trial.scene.planted orelse return error.MissingAlias;
        const before = try a.dupe(u8, try trial.rig.inputBytes());
        defer a.free(before);
        const byte = (try trial.rig.bytes(ptr, 1))[0];
        try trial.rig.put(ptr, &.{byte ^ 1});
        try expect(!std.mem.eql(u8, before, try trial.rig.inputBytes()));
        try expect(try trial.rig.intact());
        return;
    }
    shape.rows = std.math.clamp(shape.rows, 5, 8);
    try expect(try trial.prepare(shape, .nonfinite, seed));
    var planted: usize = 0;
    for (trial.scene.want) |w| planted += @intFromBool(!std.math.isFinite(w));
    try expect(planted > 0 and planted < trial.count());
    const shapes = try c.shapes(a, spec);
    defer a.free(shapes);
    for (shapes, 0..) |sh, i| {
        try expect(try trial.prepare(sh, .random, seed + i));
        try expect(trial.count() > 0);
        for (trial.scene.want) |w| try expect(std.math.isFinite(w));
        try std.testing.expectEqual(trial.count() * c.size(spec.out), (try trial.rig.outputBytes()).len);
        try expect(try trial.rig.intact());
    }
    if (spec.accum != .f32) return;
    shape = spec.served[0];
    for (spec.served) |s| if (s.k > shape.k) {
        shape = s;
    };
    shape.rows = @min(shape.rows, 4);
    try expect(try trial.prepare(shape, .stress, seed));
    const sim = try a.alloc(f64, trial.count());
    defer a.free(sim);
    const want = trial.scene.want;
    for ([_]t.g.Order{ .sequential, .pairwise, .strided }) |order| {
        for ([_]c.Accum{ .f32, .f16, .bf16 }) |acc| {
            try trial.simulate(acc, order, sim);
            var worst: f64 = 0;
            for (sim, want) |got, w| {
                try expect(std.math.isFinite(w));
                const limit = c.boundExact(spec, w);
                if (!std.math.isFinite(got)) {
                    worst = std.math.inf(f64);
                    break;
                }
                worst = @max(worst, @abs(got - w) / limit);
            }
            switch (acc) {
                .f32 => try expect(worst <= 1),
                .f16 => try expect(worst >= spec.sums.f16),
                .bf16 => try expect(worst >= spec.sums.bf16),
                .none => unreachable,
            }
        }
    }
}

test "NemoChonk gate: dense projections, logits and wide residual gate inputs separate half sums" {
    try fixture(@import("contract_dense.zig").cases);
}

test "NemoChonk gate: packed decode and sorted WMMA fixture sums distinguish both half formats" {
    try fixture(@import("contract_experts.zig").cases);
}

test "NemoChonk gate: independent coordinates cover accepted GDP ancestors and two WY panels" {
    try fixture(@import("contract_gdp.zig").cases);
}

test "NemoChonk gate: dense, short and striped MQA fixtures distinguish reduced-precision sums" {
    try fixture(@import("contract_dsa.zig").cases);
}
