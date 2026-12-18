//! Static liveness-based activation scratch zone planner: reuses dead tensor ranges with 256-byte GPU alignment.
const std = @import("std");
const ir = @import("ir.zig");
const Allocator = std.mem.Allocator;

pub const align_bytes: usize = 256;

pub const Placement = struct {
    tensor_id: ir.TensorId,
    offset: usize,
    size: usize,
    born: usize,
    last_use: usize,
};

pub const Plan = struct {
    gpa: Allocator,
    placements: []Placement,
    peak_bytes: usize,
    naive_bytes: usize,

    pub fn deinit(p: *Plan) void {
        p.gpa.free(p.placements);
        p.* = undefined;
    }

    pub fn compressionRatio(p: Plan) f64 {
        if (p.peak_bytes == 0) return 1.0;
        return @as(f64, @floatFromInt(p.naive_bytes)) / @as(f64, @floatFromInt(p.peak_bytes));
    }
};

/// Computes non-overlapping 256-byte-aligned scratch offsets for all intermediate activation tensors in `g`.
pub fn planScratch(gpa: Allocator, g: *const ir.Graph) !Plan {
    const nt = g.tensors.items.len;
    const born = try gpa.alloc(usize, nt);
    defer gpa.free(born);
    const last_use = try gpa.alloc(usize, nt);
    defer gpa.free(last_use);
    @memset(born, std.math.maxInt(usize));
    @memset(last_use, 0);

    for (g.nodes.items, 0..) |node, step| {
        markBorn(born, last_use, node.out, step);
        if (node.aux_out) |ax| markBorn(born, last_use, ax, step);
        switch (node.op) {
            .rms_norm => |o| {
                touch(last_use, o.x, step);
                touch(last_use, o.w, step);
            },
            .add => |o| {
                touch(last_use, o.a, step);
                touch(last_use, o.b, step);
            },
            .add_rms_norm => |o| {
                touch(last_use, o.a, step);
                touch(last_use, o.b, step);
                touch(last_use, o.w, step);
            },
            .linear => |o| {
                touch(last_use, o.x, step);
                touch(last_use, o.w, step);
            },
            .silu_mul => |o| {
                touch(last_use, o.gate, step);
                touch(last_use, o.up, step);
            },
            .rope_apply => |o| touch(last_use, o.x, step),
            .attn_dot => |o| {
                touch(last_use, o.q, step);
                touch(last_use, o.k, step);
                touch(last_use, o.v, step);
            },
            .kda_decay_step => |o| {
                touch(last_use, o.state, step);
                touch(last_use, o.k, step);
                touch(last_use, o.v, step);
            },
        }
    }
    for (g.tensors.items, 0..) |t, i| {
        if (t.is_output) last_use[i] = g.nodes.items.len;
    }

    var placed: std.ArrayList(Placement) = .empty;
    errdefer placed.deinit(gpa);
    var naive: usize = 0;
    var peak: usize = 0;

    for (g.tensors.items, 0..) |t, i| {
        if (t.is_weight or t.is_input or born[i] == std.math.maxInt(usize)) continue;
        const size = std.mem.alignForward(usize, t.byteCount(), align_bytes);
        naive += size;
        var candidate: usize = 0;
        while (true) {
            var bumped = false;
            for (placed.items) |other| {
                const live_overlap = !(last_use[i] < other.born or born[i] > other.last_use);
                const mem_overlap = !(candidate + size <= other.offset or candidate >= other.offset + other.size);
                if (live_overlap and mem_overlap) {
                    candidate = std.mem.alignForward(usize, other.offset + other.size, align_bytes);
                    bumped = true;
                    break;
                }
            }
            if (!bumped) break;
        }
        try placed.append(gpa, .{ .tensor_id = t.id, .offset = candidate, .size = size, .born = born[i], .last_use = last_use[i] });
        peak = @max(peak, candidate + size);
    }

    return .{ .gpa = gpa, .placements = try placed.toOwnedSlice(gpa), .peak_bytes = peak, .naive_bytes = naive };
}

fn markBorn(born: []usize, last_use: []usize, tid: ir.TensorId, step: usize) void {
    if (born[tid] == std.math.maxInt(usize)) born[tid] = step;
    if (step > last_use[tid]) last_use[tid] = step;
}

fn touch(last_use: []usize, tid: ir.TensorId, step: usize) void {
    if (step > last_use[tid]) last_use[tid] = step;
}
