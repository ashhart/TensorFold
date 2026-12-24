//! M/N tile shape for a matmul on a GPU's SM count: least tail-quantized wave time; the K split is never touched.
const std = @import("std");
const raster = @import("raster.zig");

/// Output rows (bm) and columns (bn) one CTA computes.
pub const Shape = struct { bm: u32, bn: u32 };

/// The GPU a launch fills: SMs and the CTAs of this kernel each SM holds at once.
pub const Device = struct { sms: u32, ctas_per_sm: u32 = 1 };

/// Tile shapes the planner may pick, smallest area first.
pub const shapes = [_]Shape{
    .{ .bm = 16, .bn = 64 },   .{ .bm = 16, .bn = 128 },  .{ .bm = 32, .bn = 64 },   .{ .bm = 32, .bn = 128 },
    .{ .bm = 64, .bn = 64 },   .{ .bm = 64, .bn = 128 },  .{ .bm = 128, .bn = 64 },  .{ .bm = 64, .bn = 256 },
    .{ .bm = 128, .bn = 128 }, .{ .bm = 128, .bn = 256 }, .{ .bm = 256, .bn = 128 },
};
/// The static shape a launch uses without the planner.
pub const default_shape = Shape{ .bm = 128, .bn = 128 };
/// A CTA's operand loads a K step, in MMA-element units per tile edge element.
pub const load_weight = 32;

pub fn slots(d: Device) u64 {
    return @as(u64, @max(d.sms, 1)) * @max(d.ctas_per_sm, 1);
}

pub fn gridM(m: u64, s: Shape) u32 {
    return @intCast((m + s.bm - 1) / s.bm);
}

pub fn gridN(n: u64, s: Shape) u32 {
    return @intCast((n + s.bn - 1) / s.bn);
}

/// Waves of `slots` concurrent CTAs a launch needs; the last one may run part empty.
pub fn waves(m: u64, n: u64, s: Shape, d: Device) u64 {
    const t = @as(u64, gridM(m, s)) * gridN(n, s);
    return (t + slots(d) - 1) / slots(d);
}

/// One CTA's time a K step: its MMA area plus its operand loads.
pub fn tileCost(s: Shape) u64 {
    return @as(u64, s.bm) * s.bn + load_weight * (@as(u64, s.bm) + s.bn);
}

/// A launch's time a K step: whole waves, tail included, each as long as one tile.
pub fn waveCost(m: u64, n: u64, s: Shape, d: Device) u64 {
    return waves(m, n, s, d) * tileCost(s);
}

/// Least wave cost among shapes needing no more waves than the default; ties: the default, then the larger tile.
pub fn pickShape(m: u64, n: u64, d: Device) Shape {
    std.debug.assert(m > 0 and n > 0);
    var best = default_shape;
    var least = waveCost(m, n, best, d);
    const most = waves(m, n, best, d);
    for (shapes) |s| {
        if (waves(m, n, s, d) > most) continue;
        const c = waveCost(m, n, s, d);
        if (c < least or (c == least and !std.meta.eql(best, default_shape) and s.bm * s.bn > best.bm * best.bn)) {
            least = c;
            best = s;
        }
    }
    return best;
}

/// Everything a launch's grid needs; k_tile is the caller's, returned as given, so K is reduced in the same order.
pub const Plan = struct {
    shape: Shape,
    raster: raster.Raster,
    k_tile: u32,

    pub fn ctas(p: Plan) u64 {
        return p.raster.tiles();
    }
};

/// Element bytes of the activations (A, M x K) and the weights (B, K x N).
pub const Operands = struct { a: u32 = 2, b: u32 = 2 };

/// A matmul's M/N tile shape and CTA order for a device; K stays split in k_tile steps in ascending order.
pub fn plan(m: u64, n: u64, k_tile: u32, d: Device, ops: Operands) Plan {
    const s = pickShape(m, n, d);
    const gm = gridM(m, s);
    const gn = gridN(n, s);
    const group = raster.bestGroup(gm, gn, slots(d), @as(u64, s.bm) * ops.a, @as(u64, s.bn) * ops.b);
    return .{ .shape = s, .raster = raster.Raster.init(gm, gn, group), .k_tile = k_tile };
}

/// SM counts of the GPUs the planner is checked on.
pub const devices = struct {
    pub const gb10 = Device{ .sms = 48 }; // sm_121
    pub const rtx5090 = Device{ .sms = 170 }; // sm_120
    pub const rtx4090 = Device{ .sms = 128 }; // sm_89
    pub const sm80 = Device{ .sms = 108 }; // sm_80
};
