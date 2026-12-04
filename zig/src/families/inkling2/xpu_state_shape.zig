//! Inkling 2's stream state on the Intel GPU, sized from the config: rings and the four conv states, no device.
const std = @import("std");
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");
const glue = @import("xpu_glue.zig");

/// Slots a pool holds at most: streams and saved prompts share them.
pub const max_slots = 8;
/// The four short convolutions of a visit: key, value, attention and mlp (xpu_glue.zig's kinds), three inputs each.
pub const convs = 4;
pub const conv_inputs = 3;

/// A visit's cache as a slot holds it: [kv head][ring][row] for K and again for V.
pub const Visit = struct { heads: u32, ring: u32, row: u32, global: bool };

pub const Shape = struct {
    n: u32,
    context: u32,
    window: u32,
    hidden: u32,
    geom: glue.Geometry, // the glue's: what sizes the conv log
    key_width: u32, // the key and value convolutions' width
    v: [config.max_visits]Visit,

    /// The state of a stream at `context` tokens: rings from loop.CacheLayout, conv states and log from the config.
    pub fn init(c: *const config.Text, p: *const plan_.Plan, context: u32) !Shape {
        const layout = try loop.CacheLayout.init(c, p, context);
        const geom = try glue.Geometry.fromText(c.*);
        var s: Shape = .{ .n = layout.n, .context = context, .window = c.window, .hidden = c.hidden, .geom = geom, .key_width = c.local.kv * c.local.dim, .v = undefined };
        for (s.v[0..s.n], p.visits[0..p.n_visits]) |*out, visit| {
            const layer = p.at(visit.layer);
            const slot = layout.at(visit.cache_slot);
            const row = layer.heads.dim * 2;
            const per_ring = 2 * @as(u64, row) * layer.heads.kv;
            if (slot.kv_bytes % per_ring != 0 or slot.kv_bytes / per_ring % 64 != 0) return error.Inkling2StateLayout;
            // The layout widens each conv state to FP32 for the other backends; here every state is bf16.
            if (slot.conv_bytes != 2 * s.convBytes()) return error.Inkling2StateLayout;
            out.* = .{ .heads = layer.heads.kv, .ring = @intCast(slot.kv_bytes / per_ring), .row = row, .global = layer.kind == .global };
        }
        return s;
    }

    /// Bytes of one visit's K (or V) ring in one slot.
    pub fn ringBytes(s: *const Shape, v: u32) u64 {
        const x = s.v[v];
        return @as(u64, x.heads) * x.ring * x.row;
    }

    /// Bytes of one slot's conv states of one visit: bf16, three inputs of each of the four widths.
    pub fn convBytes(s: *const Shape) u64 {
        return conv_inputs * (2 * @as(u64, s.key_width) + 2 * @as(u64, s.hidden)) * 2;
    }

    /// Width of conv `kind` (0 k, 1 v, 2 attention, 3 mlp).
    pub fn convWidth(s: *const Shape, kind: u32) u32 {
        return if (kind < 2) s.key_width else s.hidden;
    }

    /// Bytes of one slot's conv log (xpu_glue.zig): the last rows of every conv's inputs of an exact window.
    pub fn logBytes(s: *const Shape) u64 {
        return s.geom.logSlotBytes(s.n);
    }

    /// Bytes one slot takes: both rings of every visit, the conv states and the conv log.
    pub fn slotBytes(s: *const Shape) u64 {
        var n: u64 = 0;
        for (0..s.n) |v| n += 2 * s.ringBytes(@intCast(v));
        return n + @as(u64, s.n) * s.convBytes() + s.logBytes();
    }

    /// Slots a card of `size` bytes holds after `fixed` and `headroom` bytes (at most max_slots).
    pub fn slotsFit(s: *const Shape, size: u64, fixed: u64, headroom: u64) u32 {
        return @intCast(@min(max_slots, (size -| fixed -| headroom) / s.slotBytes()));
    }
};
