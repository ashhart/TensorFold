//! Byte offsets relative to the current call and one physical rank's HCA scratch.
const std = @import("std");
const hca = @import("hca.zig");

pub const Transfer = struct {
    kind: enum { z_f32, projection_f32, hidden_bf16 },
    bytes: usize,
};

const head_bytes = 32 * hca.head_dim * 2;
const z_bytes = hca.head_dim * hca.vha_rank * 4;
const hidden = 4096;
const Error = error{InvalidRows};

pub const Plan = struct {
    local: bool,
    first: usize,
    count: usize,
    /// The rows of a rank's slot, alike on both: an odd call leaves the second's last one as padding past the call.
    slot: usize,
    qrn: usize,
    pos: usize,
    cnt: usize,
    tok: usize,
    x: usize,
    o: [2]usize,
    z_stride: usize,
    wb_stride: usize,
    ops: [2]Transfer,

    pub fn transfers(p: *const Plan) []const Transfer {
        return p.ops[0..if (p.local) @as(usize, 1) else 2];
    }

    /// Check the input and output views, scratch lifetimes and per-peer payloads before launching a virtual rank.
    pub fn validate(p: Plan, n: usize, width: usize, rank: usize) Error!void {
        try checkShape(n, width, rank);
        if (!p.local) {
            if (!std.meta.eql(p, try plan(n, width, rank))) return error.InvalidRows;
            return;
        }
        if (n <= 8 or p.slot != (n + 1) / 2 or p.first != rank * p.slot) return error.InvalidRows;
        if (p.count != @min(p.slot, n - p.first)) return error.InvalidRows;
        if (p.pos != 4 * p.first or p.cnt != p.pos or p.tok != width * p.pos) return error.InvalidRows;
        if (p.qrn != 2048 * p.first or p.x != 8192 * p.first) return error.InvalidRows;
        if (p.o[0] != 0 or p.o[1] != p.count * head_bytes) return error.InvalidRows;
        if (p.z_stride != p.count * z_bytes or p.wb_stride != p.count * hidden * 4) return error.InvalidRows;
        if (p.ops[0].kind != .hidden_bf16 or p.ops[0].bytes != p.slot * hidden * 2) return error.InvalidRows;
    }
};

fn checkShape(n: usize, width: usize, rank: usize) Error!void {
    if (n == 0 or n > 1048576 or width < hca.window or width > hca.window + 1048576 / hca.ratio or rank > 1)
        return error.InvalidRows;
}

/// Real TP=2 only. Verify windows keep the two original gathers.
pub fn plan(n: usize, width: usize, rank: usize) Error!Plan {
    try checkShape(n, width, rank);
    const local = n > 8;
    const slot = if (local) (n + 1) / 2 else n;
    const first = if (local) rank * slot else 0;
    const count = @min(slot, n - first);
    return .{
        .local = local,
        .first = first,
        .count = count,
        .slot = slot,
        .qrn = first * 1024 * 2,
        .pos = first * 4,
        .cnt = first * 4,
        .tok = first * width * 4,
        .x = first * hidden * 2,
        .o = .{ 0, if (local) count * head_bytes else 0 },
        .z_stride = count * z_bytes,
        .wb_stride = count * hidden * 4,
        .ops = .{
            if (local) .{ .kind = .hidden_bf16, .bytes = slot * hidden * 2 } else .{ .kind = .z_f32, .bytes = n * z_bytes },
            .{ .kind = .projection_f32, .bytes = n * hidden * 4 },
        },
    };
}
