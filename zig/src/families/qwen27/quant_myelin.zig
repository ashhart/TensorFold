//! --myelin's hooks into quant_gpu.zig: the lane projection choice, and open kernels on the keys their verifier runs.
const lane = @import("core").lane_projection;
const Dispatch = @import("myelin_open.zig").Dispatch;

/// The lane projection a reg or q8g64 dispatch runs; returning `baseline` keeps main's kernel.
pub const Hook = struct {
    ctx: *anyopaque,
    dispatch: *const fn (
        ctx: *anyopaque,
        n: u32,
        k: u32,
        bits: u8,
        group: u16,
        sk: u8,
        skip: u32,
        cut: [2]u32,
        output_f32: bool,
        prompt: bool,
        external_sums: bool,
        rows: u32,
        long_prompt: bool,
        w: lane.Ref,
        sb: lane.Ref,
        baseline: *const lane.Projection,
    ) *const lane.Projection,
};

/// Open kernels (norm, input_norm, mlp, xsum) only where their verifier runs: no shift and 64-wide sums or none.
pub fn open(hook: ?@import("myelin_open.zig").Hook, key: anytype, p: @import("metal").Pipeline, rows: u32) Dispatch {
    const mh = hook orelse return .{ .pipe = p };
    const ok: u8 = switch (key.kind) {
        .norm => 0,
        .input_norm => 1,
        .mlp => 2,
        .xsum => 3,
        else => return .{ .pipe = p },
    };
    if (key.shift or (key.xs and key.xs_group != 64)) return .{ .pipe = p };
    return mh.dispatch(mh.ctx, ok, key.k, key.n, key.xs, "", p, rows);
}
