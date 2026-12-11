//! Which kernels a prompt chunk's routed experts take, from the formats of their gate, up and down projections.
const std = @import("std");
const affine = @import("affine.zig");
const affine_mm = @import("../../core/affine_mm.zig");
const gather = @import("gather.zig");
const Affine = affine.Affine;

/// The opt-in for the 5, 6 and 8-bit group products; off, those widths keep the sorted row gather.
pub const name = "TF_GLM_ROUTED_NAX_WIDE";

/// The flag as load reads it: unset, blank and 0 are off, 1 is on, any other text is refused.
pub fn setting(raw: ?[]const u8) !bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

/// Whether `q` takes the generated kernels: one width, 4 bits in groups of 64 (the uniform checkpoints' launches).
pub fn native(q: Affine) bool {
    return q.more == 0 and q.bits == 4 and q.group == 64;
}

/// Existing tensor gathers keep their dispatch; other supported formats gather with the sorted row arithmetic.
pub const Routed = enum { mm4, mm2, mm5, mm6, mm8, gather, rows };

/// `nax_wide` off is the choice before the 5, 6 and 8-bit group products existed: they reduce in another order.
pub fn routed(gate: Affine, up: Affine, down: Affine, nax_wide: bool) Routed {
    if (native(gate) and native(up) and native(down)) return .mm4;
    if (gate.more == 0 and up.more == 0 and down.more == 0 and gate.group == 64 and up.group == 64 and down.group == 64 and gate.bits == up.bits and gate.bits == down.bits) {
        if (gate.bits == 2) return .mm2;
        if (nax_wide and gate.bits == 5) return .mm5;
        if (nax_wide and gate.bits == 6) return .mm6;
        if (nax_wide and gate.bits == 8) return .mm8;
    }
    for ([_]Affine{ gate, up, down }) |q| if (!gather.supported(q)) return .rows;
    return .gather;
}

/// The group-product pipelines of a `.mm2`, `.mm5`, `.mm6` or `.mm8` choice, from wide.zig's `Pipes`.
pub fn routedMm(p: anytype, path: Routed) affine_mm.Pipes {
    return switch (path) {
        .mm2 => p.mm2,
        .mm5 => p.mm5,
        .mm6 => p.mm6,
        .mm8 => p.mm8,
        .mm4, .gather, .rows => unreachable,
    };
}
