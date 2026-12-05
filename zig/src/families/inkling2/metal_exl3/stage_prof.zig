//! TF_INK_STAGE_MS's stage bookkeeping: one encoder a stage when split, one for the pass otherwise.
const std = @import("std");
const mtl = @import("metal");

/// The pass stages a stagems line reports, in encode order; the x_ stages subdivide experts.
pub const Stage = enum { prep, proj, attend, attn_out, residual, gate_norm, router, experts, mlp_out, final, x_group, x_compact, x_gate, x_up, x_swiglu, x_down, x_combine };
pub const stage_count = @typeInfo(Stage).@"enum".field_names.len;
pub const experts_stage = @backingInt(Stage.experts);
pub const x_first = @backingInt(Stage.x_group);

/// The most visits a plan has (five core passes).
pub const max_visits = 72;

/// A split pass's GPU ms visit by visit, beside its stagems line.
pub fn visitLine(buf: []u8, rows: usize, ms: []const f64, final: f64, total: f64) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try w.print("visitms rows={d} visits={d} final={d:.3} total={d:.3} v=", .{ rows, ms.len, final, total });
    for (ms, 0..) |v, i| try w.print("{s}{d:.3}", .{ if (i == 0) "" else ",", v });
    return w.buffered();
}

/// A pass's compute encoder: runShared's buffers untouched, or one a stage when split.
pub const Stages = struct {
    queue: mtl.Queue,
    split: bool,
    weights_declared: bool = false,
    cb: ?mtl.CommandBuffer = null,
    e: ?mtl.ComputeEncoder = null,
    ms: [stage_count]f64 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
    /// When split: the GPU ms of each visit of the pass, in plan order.
    visit_ms: [max_visits]f64 = @splat(0),
    /// The compact kernel's nactive, summed over the visits that took the units path.
    active: u64 = 0,
    /// rows * topk summed over the EXL3 visits.
    pairs: u64 = 0,
    /// Visits whose expert stage did not take the tensor-unit path.
    nounits: u32 = 0,

    pub fn sum(st: *const Stages) f64 {
        var total: f64 = 0;
        for (st.ms) |v| total += v;
        return total;
    }

    /// The encoder the next kernels record into, opening a command buffer when one ended.
    pub fn enc(st: *Stages) mtl.ComputeEncoder {
        if (st.e == null) {
            st.cb = st.queue.commandBuffer();
            st.e = st.cb.?.compute(.concurrent);
        }
        return st.e.?;
    }

    /// The just-encoded stage ends at a command-buffer boundary; its GPU span accumulates.
    pub fn boundary(st: *Stages, stage: Stage) !mtl.ComputeEncoder {
        if (!st.split) return st.e.?;
        const cb = st.cb.?;
        st.e.?.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop stage {s}: {s}", .{ @tagName(stage), msg });
            return error.GpuFailed;
        }
        st.ms[@backingInt(stage)] += cb.gpuSeconds() * 1e3;
        st.cb = null;
        st.e = null;
        return st.enc();
    }
};

test "vl readout cost: a visitms line lists a split pass's GPU ms visit by visit, then nothing else" {
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings(
        "visitms rows=1 visits=3 final=0.250 total=2.000 v=0.500,1.000,0.250",
        try visitLine(&buf, 1, &.{ 0.5, 1.0, 0.25 }, 0.25, 2.0),
    );
    var small: [24]u8 = undefined;
    try std.testing.expectError(error.WriteFailed, visitLine(&small, 1, &.{ 0.5, 1.0, 0.25 }, 0.25, 2.0));
}
