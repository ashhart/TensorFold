//! Physical layers and independent execution-state slots for the Looped Flash Next core; no serving scheduler.
const std = @import("std");
const config = @import("looped_config.zig");

pub const max_steps = config.base_layers + 7 * config.core_len;

pub const Lora = enum { none, core, coda };

pub const Step = struct {
    layer: usize,
    pass: usize,
    delta: ?usize = null,
    attention: ?usize = null,
    entry: bool = false,
    mixer: bool = false,
    lora: Lora = .none,
};

pub const Schedule = struct {
    steps: [max_steps]Step = undefined,
    len: usize = 0,
    deltas: usize = 0,
    attentions: usize = 0,

    pub fn slice(s: *const Schedule) []const Step {
        return s.steps[0..s.len];
    }

    fn add(s: *Schedule, linear: []const bool, layer: usize, pass: usize, loops: usize) void {
        const is_linear = linear[layer];
        const extra = pass > 0 and layer >= config.core_start and layer < config.core_end;
        const lora: Lora = if (extra) .core else if (loops > 1 and layer >= config.core_end and layer < config.core_end + 8) .coda else .none;
        s.steps[s.len] = .{
            .layer = layer,
            .pass = pass,
            .delta = if (is_linear) linearSlot(layer, pass) else null,
            .attention = if (!is_linear) attentionSlot(layer, pass) else null,
            .entry = extra and layer == config.core_start,
            .mixer = extra,
            .lora = lora,
        };
        s.len += 1;
        s.deltas += @intFromBool(is_linear);
        s.attentions += @intFromBool(!is_linear);
    }
};

pub fn linearIndex(layer: usize) usize {
    return layer - layer / 4;
}

pub fn attentionIndex(layer: usize) usize {
    return layer / 4;
}

pub fn linearSlot(layer: usize, pass: usize) usize {
    return linearIndex(layer) + pass * 12;
}

pub fn attentionSlot(layer: usize, pass: usize) usize {
    return attentionIndex(layer) + pass * 4;
}

fn valid(linear: []const bool) bool {
    if (linear.len != config.base_layers) return false;
    for (linear, 0..) |is_linear, layer| {
        if (is_linear != (layer % 4 != 3)) return false;
    }
    return true;
}

/// Build L0..15, each core pass, then L32..47. T=1 is exactly the stock 48-layer identity.
pub fn build(linear: []const bool, loops: usize) error{ BadLoopCount, BadLayerLayout }!Schedule {
    if (loops < 1 or loops > 8) return error.BadLoopCount;
    if (!valid(linear)) return error.BadLayerLayout;
    var s: Schedule = .{};
    for (0..loops) |pass| {
        const begin: usize = if (pass == 0) 0 else config.core_start;
        const end: usize = if (pass == 0 and loops == 1) config.base_layers else config.core_end;
        for (begin..end) |layer| s.add(linear, layer, pass, loops);
    }
    if (loops > 1) for (config.core_end..config.base_layers) |layer| s.add(linear, layer, 0, loops);
    return s;
}
