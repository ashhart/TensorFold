//! Metal WSP readout_only kernel contract, dispatch geometry, and deterministic host emulator.
const std = @import("std");
const wsp = @import("lanes").wsp;
const wr = @import("wsp_readout.zig");

/// Threads per threadgroup matching zig/kernels/metal/core/wsp_readout.metal (4 SIMD groups of 32).
pub const threads_per_group: u32 = 128;

/// Kernel entry symbols in zig/kernels/metal/core/wsp_readout.metal.
pub const symbols = struct {
    pub const bf16 = "tf_wsp_readout_bf16";
    pub const f32_rows = "tf_wsp_readout_f32";
};

/// Reference model depth and hidden width profiles for Metal WSP bring-up.
pub const Profile = struct {
    layers: u32,
    hidden: u32,

    pub const inkling2_mini: Profile = .{ .layers = 32, .hidden = 2560 };
    pub const qwen4_moe: Profile = .{ .layers = 40, .hidden = 2048 };
};

/// Constant buffer layout matching `struct WspParams` in wsp_readout.metal byte-for-byte.
pub const KernelParams = extern struct {
    width: u32,
    row_count: u32,
    probe_count: u32,
    mode: u32,
    readout_only: u32,
};

comptime {
    std.debug.assert(@sizeOf(KernelParams) == 20);
    std.debug.assert(@offsetOf(KernelParams, "width") == 0);
    std.debug.assert(@offsetOf(KernelParams, "row_count") == 4);
    std.debug.assert(@offsetOf(KernelParams, "probe_count") == 8);
    std.debug.assert(@offsetOf(KernelParams, "mode") == 12);
    std.debug.assert(@offsetOf(KernelParams, "readout_only") == 16);
}

/// Validated Metal grid, threadgroup, output sizing, and constant parameters for one tapped batch.
pub const DispatchPlan = struct {
    grid: [3]u32,
    threadgroup: [3]u32,
    out_elems: usize,
    out_bytes: usize,
    params: KernelParams,

    pub fn init(plan: *const wr.Plan, rows: u32, max_rows: u32) !DispatchPlan {
        if (rows == 0 or max_rows == 0 or rows > max_rows) return error.WspRowCount;
        if (plan.width == 0 or plan.width > wsp.max_width) return error.WspProbeWidth;
        if (plan.probes.len == 0 or plan.probes.len > wsp.max_probes) return error.WspProbeCount;
        const probes_u32: u32 = @intCast(plan.probes.len);
        const elems = std.math.mul(usize, rows, probes_u32) catch return error.WspOutputOverflow;
        const bytes = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.WspOutputOverflow;
        return .{
            .grid = .{ probes_u32, rows, 1 },
            .threadgroup = .{ threads_per_group, 1, 1 },
            .out_elems = elems,
            .out_bytes = bytes,
            .params = .{
                .width = plan.width,
                .row_count = rows,
                .probe_count = probes_u32,
                .mode = @backingInt(plan.mode),
                .readout_only = 1,
            },
        };
    }
};

fn simdReduce(lanes: *[32]f32) f32 {
    var step: usize = 16;
    while (step > 0) : (step >>= 1) {
        for (0..32) |lane| {
            if (lane + step < 32) lanes[lane] += lanes[lane + step];
        }
    }
    return lanes[0];
}

fn widen(v: anytype) f32 {
    return if (@TypeOf(v) == u16) @bitCast(@as(u32, v) << 16) else v;
}

fn emulateAny(comptime T: type, plan: ?*const wr.Plan, layer: u32, rows: []const T, row_count: u32, out: []f32, readout_only: bool) !bool {
    const p = plan orelse return false;
    if (!readout_only) return false;
    if (layer != p.layer) return false;
    const expected_in = std.math.mul(usize, row_count, p.width) catch return error.WspProbeWidth;
    if (rows.len != expected_in) return error.WspProbeWidth;
    const expected_out = std.math.mul(usize, row_count, p.probes.len) catch return error.WspOutput;
    if (out.len != expected_out) return error.WspOutput;
    for (rows) |v| if (!std.math.isFinite(widen(v))) return error.WspNonFiniteRow;

    for (0..row_count) |r| {
        const row = rows[r * p.width ..][0..p.width];
        for (p.probes, 0..) |probe, pi| {
            var sg_dot: [4]f32 = @splat(0);
            var sg_x2: [4]f32 = @splat(0);
            for (0..4) |sg| {
                var lane_dot: [32]f32 = @splat(0);
                var lane_x2: [32]f32 = @splat(0);
                for (0..32) |lane| {
                    const tid = sg * 32 + lane;
                    var i: usize = tid;
                    var acc_d: f32 = 0;
                    var acc_x: f32 = 0;
                    while (i < p.width) : (i += threads_per_group) {
                        const xv = widen(row[i]);
                        acc_d += xv * probe.weights[i];
                        if (p.mode == .cosine) acc_x += xv * xv;
                    }
                    lane_dot[lane] = acc_d;
                    lane_x2[lane] = acc_x;
                }
                sg_dot[sg] = simdReduce(&lane_dot);
                if (p.mode == .cosine) sg_x2[sg] = simdReduce(&lane_x2);
            }
            const total_dot = ((sg_dot[0] + sg_dot[1]) + sg_dot[2]) + sg_dot[3];
            const total_x2 = if (p.mode == .cosine) (((sg_x2[0] + sg_x2[1]) + sg_x2[2]) + sg_x2[3]) else 0;
            const norm_f32: f32 = @floatCast(p.norms[pi]);
            const result: f32 = switch (p.mode) {
                .dot => probe.bias + total_dot,
                .projection => total_dot / norm_f32,
                .cosine => blk: {
                    const denom = norm_f32 * @sqrt(total_x2);
                    if (!(denom > 0)) return error.WspZeroRow;
                    break :blk std.math.clamp(total_dot / denom, -1.0, 1.0);
                },
            };
            out[r * p.probes.len + pi] = result;
        }
    }
    return true;
}

/// Host model of tf_wsp_readout_bf16; null plan, readout_only=false, or wrong layer is a no-op.
pub fn emulateBf16(plan: ?*const wr.Plan, layer: u32, rows: []const u16, row_count: u32, out: []f32, readout_only: bool) !bool {
    return emulateAny(u16, plan, layer, rows, row_count, out, readout_only);
}

/// Host model of tf_wsp_readout_f32; null plan, readout_only=false, or wrong layer is a no-op.
pub fn emulateF32(plan: ?*const wr.Plan, layer: u32, rows: []const f32, row_count: u32, out: []f32, readout_only: bool) !bool {
    return emulateAny(f32, plan, layer, rows, row_count, out, readout_only);
}

/// Tap a batch of BF16 rows through the Metal contract emulator and push each reading into `sink`.
pub fn tapBatchBf16(a: std.mem.Allocator, plan: ?*const wr.Plan, sink: *wr.Sink, first_token: u64, layer: u32, rows: []const u16, row_count: u32) !usize {
    const p = plan orelse return 0;
    if (layer != p.layer) return 0;
    const dp = try DispatchPlan.init(p, row_count, row_count);
    const buf = try a.alloc(f32, dp.out_elems);
    defer a.free(buf);
    if (!try emulateBf16(p, layer, rows, row_count, buf, true)) return 0;
    for (0..row_count) |r| {
        for (0..p.probes.len) |pi| {
            sink.push(.{ .token = first_token + r, .layer = layer, .probe = @intCast(pi), .mode = p.mode, .value = buf[r * p.probes.len + pi] });
        }
    }
    return dp.out_elems;
}
