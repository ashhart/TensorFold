//! Hybrid sliding-window attention from config.json: which layers read keys through a window, and from where.
const std = @import("std");

/// Layers a plan describes at most.
pub const max_layers = 512;
pub const Mask = std.bit_set.StaticBitSet(max_layers);

pub const Error = error{ BadSlidingWindow, UnsupportedLayerType, AmbiguousSlidingWindow };

/// Sliding layers read the `window` newest keys, the row's own included; every other layer reads all keys.
pub const Plan = struct {
    window: u32,
    layers: u32,
    sliding: Mask,

    /// The first key a row at `pos` reads on `layer`: transformers and llama.cpp both hide `q - k >= window`.
    pub fn firstKey(p: Plan, layer: usize, pos: usize) usize {
        return if (p.sliding.isSet(layer)) (pos + 1) -| p.window else 0;
    }

    /// Some layers slide and some attend to every key.
    pub fn hybrid(p: Plan) bool {
        return p.sliding.count() < p.layers;
    }

    /// The layers that attend to every key.
    pub fn full(p: Plan) Mask {
        var m = p.sliding.complement();
        m.setRangeValue(.{ .start = p.layers, .end = max_layers }, false);
        return m;
    }
};

/// The plan for `window` over the `sliding` layers; null when no key is ever hidden.
pub fn fromMask(window: u64, sliding: Mask, layers: usize, context: u64) Error!?Plan {
    if (layers == 0 or layers > max_layers) return error.BadSlidingWindow;
    var outside = sliding;
    outside.setRangeValue(.{ .start = 0, .end = layers }, false);
    if (outside.count() != 0) return error.BadSlidingWindow;
    // positions stay below the context, so a window as long as the context hides nothing
    if (window == 0 or window >= context or sliding.count() == 0) return null;
    if (window > std.math.maxInt(u32)) return error.BadSlidingWindow;
    return .{ .window = @intCast(window), .layers = @intCast(layers), .sliding = sliding };
}

/// config.json's window fields as stored; absent ones are null.
pub const Fields = struct {
    layer_types: ?std.json.Value = null,
    sliding_window: ?std.json.Value = null,
    use_sliding_window: ?std.json.Value = null,
    max_window_layers: ?std.json.Value = null,

    pub fn of(o: std.json.ObjectMap) Fields {
        return .{
            .layer_types = o.get("layer_types"),
            .sliding_window = o.get("sliding_window"),
            .use_sliding_window = o.get("use_sliding_window"),
            .max_window_layers = o.get("max_window_layers"),
        };
    }
};

/// The plan transformers runs for config.json over `layers` layers and `context` positions; null hides no key.
pub fn fromConfig(f: Fields, layers: usize, context: u64) Error!?Plan {
    if (layers == 0 or layers > max_layers) return error.BadSlidingWindow;
    const types = try layerTypes(f.layer_types, layers);
    const named = if (types) |m| m.count() != 0 else false;
    const use = switch (f.use_sliding_window orelse .null) {
        .null => true,
        .bool => |b| b,
        else => return error.BadSlidingWindow,
    };
    // transformers drops the window when use_sliding_window is false, so its value is never read
    if (!use) return if (named) error.AmbiguousSlidingWindow else null;
    const window: ?u64 = switch (f.sliding_window orelse .null) {
        .null => null,
        .integer => |i| if (i >= 1) @as(u64, @intCast(i)) else return error.BadSlidingWindow,
        else => return error.BadSlidingWindow,
    };
    if (types) |m| {
        if (named and window == null) return error.AmbiguousSlidingWindow;
        return fromMask(window orelse 0, m, layers, context);
    }
    const w = window orelse return null;
    // without layer_types, families disagree on which layers max_window_layers names
    if (f.max_window_layers) |m| if (m != .null) return error.AmbiguousSlidingWindow;
    var all: Mask = .empty;
    all.setRangeValue(.{ .start = 0, .end = layers }, true);
    return fromMask(w, all, layers, context);
}

/// layer_types as a mask of its sliding_attention entries; null when absent.
fn layerTypes(v: ?std.json.Value, layers: usize) Error!?Mask {
    const types = v orelse return null;
    if (types == .null) return null;
    if (types != .array or types.array.items.len != layers) return error.BadSlidingWindow;
    var m: Mask = .empty;
    for (types.array.items, 0..) |kind, i| {
        if (kind != .string) return error.BadSlidingWindow;
        if (std.mem.eql(u8, kind.string, "sliding_attention")) {
            m.set(i);
        } else if (!std.mem.eql(u8, kind.string, "full_attention")) return error.UnsupportedLayerType;
    }
    return m;
}

/// The first key a row reads on `layer` under an optional plan: null reads every key.
pub fn firstKey(plan: ?Plan, layer: usize, pos: usize) usize {
    return if (plan) |p| p.firstKey(layer, pos) else 0;
}

test {
    _ = @import("swa_layers_test.zig");
}
