//! Opt-in NVFP4 decode up projection and activation dispatch.
const cuda = @import("cuda");

/// TF_Q35_MLP_ACT_FUSED decode rows: up writes `act` from the gate's rows, mlp_act's bytes; false: not taken.
pub fn run(e: anytype, gate: anytype, up: @TypeOf(gate), down: @TypeOf(gate), x: u64, gate_rows: u64, act: u64, rows: usize, prompt: bool, rows_at: u64) !bool {
    const k = if (e.mo) |*m| m else return false;
    if (!k.act_fused or prompt or e.learning != null) return false;
    if (gate != .ql or up != .ql or down != .ql or gate.ql != .nvfp4 or up.ql != .nvfp4 or down.ql != .nvfp4) return false;
    const f = k.lane.up_act orelse return false;
    const u = up.ql.nvfp4;
    if (gate.ql.nvfp4.n != u.n or gate.ql.nvfp4.k != u.k or !cuda.qmmf_act.eligible(k.lane, rows, u)) return false;
    if (@import("cuda_launch_trace.zig").active) |t| {
        try t.note(.o); // the one launch that replaces up's projection and mlp_act
        return true;
    }
    try cuda.qmmf_act.launch(f, k.lane, e.stream, x, u.k, rows, u, gate_rows, act, rows_at);
    return true;
}

test "MLP activation: off dispatch leaves the original projection and activation launches to its caller" {
    const std = @import("std");
    const Mock = struct {
        var calls: usize = 0;
        fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            calls += 1;
            return 0;
        }
    };
    const Ql = union(enum) { nvfp4: cuda.qmmf.Weight, other: void };
    const Proj = union(enum) { ql: Ql, other: void };
    const Kernels = struct { lane: cuda.qmmf.Lane, act_fused: bool = false };
    const Engine = struct { mo: ?Kernels, learning: ?u8 = null, stream: cuda.Stream };
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Mock.launch;
    var lane: cuda.qmmf.Lane = undefined;
    lane.up_act = .{ .d = &driver, .handle = @ptrFromInt(1) };
    lane.clusters = false;
    lane.prompt = null;
    lane.prompt_k32 = null;
    lane.half_n = null;
    lane.fp4_wide = null;
    lane.pdl = false;
    var e: Engine = .{ .mo = .{ .lane = lane }, .stream = .{ .d = &driver, .handle = null } };
    const p: Proj = .{ .ql = .{ .nvfp4 = .{ .mode = .fp4, .codes = 1, .scales = 2, .n = 17408, .k = 5120, .npad = 17408 } } };
    Mock.calls = 0;
    for (1..17) |m| try std.testing.expect(!try run(&e, p, p, p, 0, 0, 0, m, false, 0));
    try std.testing.expectEqual(@as(usize, 0), Mock.calls);
    e.mo.?.act_fused = true;
    try std.testing.expect(try run(&e, p, p, p, 0, 0, 0, 1, false, 0));
    try std.testing.expectEqual(@as(usize, 1), Mock.calls);
    try std.testing.expect(!try run(&e, p, p, p, 0, 0, 0, 1, true, 0));
    e.learning = 1;
    try std.testing.expect(!try run(&e, p, p, p, 0, 0, 0, 1, false, 0));
    e.learning = null;
    try std.testing.expect(!try run(&e, p, p, p, 0, 0, 0, 17, false, 0));
    try std.testing.expectEqual(@as(usize, 1), Mock.calls);
}
