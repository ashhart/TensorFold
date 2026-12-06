//! An external drafter's taps: each tapped layer's output streams, reduced, into the stream's ring by position.
//! One engine serves a process, so the plan and the rings' table are the module's; a pass finds its ring by Seq.gen.
//! Adapted from drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark (Apache-2.0).
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");

/// The streams' mean, their sum, one stream alone, or the next layer's mixed read-out row (TF_FLASHNEXT_TAP).
pub const Mode = enum(u8) { mean = 0, sum = 1, stream0 = 2, stream1 = 3, stream2 = 4, stream3 = 5, mixed = 6 };

pub const Plan = struct {
    layers: [8]u32 = @splat(0),
    n: usize = 0,
    /// Rows a ring holds: position p's taps sit at row p % ring_rows.
    ring_rows: usize = 0,
    mode: Mode = .mean,

    pub fn rowBytes(p: Plan) usize {
        return p.n * wt.dims * 2;
    }
};

pub var plan: Plan = .{};

const Ring = struct { gen: u64, ptr: u64 };
var rings: [128]Ring = undefined;
var held: usize = 0;

pub fn on() bool {
    return plan.n > 0;
}

/// The ring of the sequence numbered `gen` (never 0: the draft head's own views carry it).
pub fn bind(gen: u64, ptr: u64) !void {
    if (gen == 0 or held == rings.len) return error.TooManyTapRings;
    rings[held] = .{ .gen = gen, .ptr = ptr };
    held += 1;
}

pub fn unbind(gen: u64) void {
    for (rings[0..held], 0..) |r, i| if (r.gen == gen) {
        held -= 1;
        rings[i] = rings[held];
        return;
    };
}

fn ringOf(gen: u64) ?u64 {
    for (rings[0..held]) |r| if (r.gen == gen) return r.ptr;
    return null;
}

/// After layer `layer`'s attention read-out: the output of layer `layer - 1`, when tapped, into each row's ring.
pub fn capture(pass: anytype, layer: usize, n: usize) !void {
    if (plan.n == 0 or layer == 0) return;
    const slot = std.mem.indexOfScalar(u32, plan.layers[0..plan.n], @intCast(layer - 1)) orelse return;
    if (comptime !@hasDecl(@TypeOf(pass.tri), "tapRows")) return;
    const s = pass.s;
    const mixed = plan.mode == .mixed;
    const src = if (mixed) s.mixed else s.h;
    const ss: usize = if (mixed) 1 else wt.streams;
    const mode: usize = if (mixed) 2 else @intFromEnum(plan.mode);
    const row = ss * wt.dims * 2;
    const width = plan.n * wt.dims;
    if (pass.lanes.len > 0) {
        var row0: usize = 0;
        for (pass.lanes, 0..) |l, i| {
            if (ringOf(l.seq.gen)) |ring| try pass.tri.tapRows(src + row0 * row, s.pos + i * 16, ring, plan.ring_rows, width, slot * wt.dims, l.rows, wt.dims, ss, mode);
            row0 += l.rows;
        }
        return;
    }
    const ring = ringOf(pass.seq.gen) orelse return;
    var r0: usize = 0;
    while (r0 < n) : (r0 += parts.att_rows) {
        try pass.tri.tapRows(src + r0 * row, s.pos + (r0 / parts.att_rows) * 16, ring, plan.ring_rows, width, slot * wt.dims, @min(parts.att_rows, n - r0), wt.dims, ss, mode);
    }
}

test "a ring is found by its sequence's number until it is unbound, and number 0 is refused" {
    held = 0;
    try bind(7, 0x1000);
    try bind(9, 0x2000);
    try std.testing.expectEqual(@as(?u64, 0x2000), ringOf(9));
    unbind(7);
    try std.testing.expectEqual(@as(?u64, null), ringOf(7));
    try std.testing.expectEqual(@as(?u64, 0x2000), ringOf(9));
    try std.testing.expectError(error.TooManyTapRings, bind(0, 0x3000));
    unbind(9);
}
