//! Opt-in: a prompt's routed experts of mixed g64 widths on each projection's own affine_mm pipelines.
const std = @import("std");
const affine = @import("affine.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const wide = @import("wide.zig");
const Affine = affine.Affine;

/// Off by default: those layers keep the sorted row gathers' bytes (gather.zig), as affine_mm sums in another order.
pub const switch_name = "TF_GLM_MIXED_NAX";

/// The widths with an affine_mm in groups of 64: 4 the engine's mm_bf16, the others wide.zig's.
pub const widths = [_]u8{ 2, 4, 5, 6, 8 };

/// Gate and up's shared width, and down's own.
pub const Plan = struct { gate_up: u8, down: u8 };

/// One run of plain affine codes at a compiled width in groups of 64 (no FP8, no split stack).
pub fn tiled(q: Affine) bool {
    return q.more == 0 and !q.fp8 and q.group == 64 and std.mem.indexOfScalar(u8, &widths, q.bits) != null;
}

/// Opted-in layers the sorted gathers would take, with whole tiles; null leaves the existing dispatch.
pub fn plan(on: bool, gate: Affine, up: Affine, down: Affine) ?Plan {
    if (!on or wide.routed(gate, up, down, false) != .gather) return null;
    if (!tiled(gate) or !tiled(up) or !tiled(down) or gate.bits != up.bits) return null;
    if (gate.n != up.n or gate.k != up.k or down.k != gate.n) return null;
    // affine_mm.gatherGlu's and gatherTo's tiles
    if (gate.n % 32 != 0 or gate.k % 64 != 0 or down.n % 64 != 0 or down.k % 64 != 0) return null;
    return .{ .gate_up = gate.bits, .down = down.bits };
}

/// The affine_mm pipelines compiled for `bits` in groups of 64.
pub fn pipes(bits: u8, mm4: affine_mm.Pipes, w: *const wide.Pipes) affine_mm.Pipes {
    return switch (bits) {
        4 => mm4,
        2 => w.mm2,
        5 => w.mm5,
        6 => w.mm6,
        8 => w.mm8,
        else => unreachable, // plan admits only `widths`
    };
}
