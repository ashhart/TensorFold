//! One load owns its capacity and rotary policy; planning a later load changes no live engine.
const std = @import("std");
const shape_mod = @import("flashnext_memory").shape;
pub const trained: usize = @import("flashnext_memory").trained;
pub const minimum: usize = @import("flashnext_memory").prompt.PMAX;
pub const maximum: usize = 4 * trained + 64;
/// `--horizon-kv`: keys and values past the newest `window` tokens go to a file under `dir`, read back exactly.
pub const Horizon = struct {
    dir: []const u8,
    window: usize = 32768,
    /// The shortest window: a whole prompt chunk past the newest rows the selector always reads.
    pub const least: usize = minimum + 4096;

    fn check(h: Horizon) !void {
        if (h.dir.len == 0 or h.window < least or h.window % 4 != 0) return error.HorizonWindow;
    }
};
pub const Settings = struct {
    capacity: usize = trained,
    factor: f64 = 0,
    startup_extra: u64 = 0,
    ssd_experts: ?u64 = null,
    ple_on_ssd: bool = false,
    fsr_trace: ?[]const u8 = null,
    horizon: ?Horizon = null,
    pub fn staggered(s: Settings) bool {
        return s.ssd_experts == null and !s.ple_on_ssd and s.fsr_trace == null and s.paged() == null;
    }
    /// The attention window and its folder when shorter than the context; else every row stays in memory.
    pub fn paged(s: Settings) ?Horizon {
        const h = s.horizon orelse return null;
        return if (h.window < s.capacity) h else null;
    }
    /// Tokens an attention layer's key and value buffers hold a head: the row stride its kernels read by.
    pub fn physical(s: Settings) usize {
        return if (s.paged()) |h| h.window else s.capacity;
    }
    pub fn sibling(s: Settings, paired: bool) bool {
        return s.staggered() or paired;
    }
    pub fn validate(s: Settings, paired: bool) !void {
        if (paired and (s.ssd_experts != null or s.ple_on_ssd or s.fsr_trace != null or s.paged() != null)) return error.FsrNeedsSingleMetalDevice;
        if (s.horizon) |h| try h.check();
        if (s.capacity < minimum or s.capacity > maximum or s.capacity % 4 != 0) return error.ContextTooLong;
        if (s.factor == 0) {
            if (s.capacity > trained + 64) return error.BadRotaryPolicy;
        } else if (s.factor != 4 or s.capacity <= trained) return error.BadRotaryPolicy;
        if (paired and s.factor > 0) return error.LongWindowPairUnsupported;
    }
};
pub const Choice = struct { settings: Settings = .{}, refusal: ?[]const u8 = null };
pub fn plan(window: i64, native: i64, margin: i64, paired: bool) !Choice {
    if (window < 0 or margin < 0) return error.ContextTooLong;
    if (native <= 0 or window == 0 or window == native) return .{};
    if (paired and window > native) return .{ .refusal = "--context past the trained window is served on one Mac; the --speed-up pair reads up to it" };
    const n = std.math.cast(usize, window) orelse return error.ContextTooLong;
    const extra = std.math.cast(usize, margin) orelse return error.ContextTooLong;
    const requested = std.math.add(usize, n, extra) catch return error.ContextTooLong;
    if (requested > maximum) return error.ContextTooLong;
    const cap = std.mem.alignForward(usize, @max(requested, minimum), 4);
    const settings: Settings = .{ .capacity = cap, .factor = if (window > native) 4 else 0 };
    try settings.validate(false);
    return .{ .settings = settings };
}

pub fn request(window: i64, native: i64, margin: i64, paired: bool, why: *[]const u8) !Settings {
    const choice = try plan(window, native, margin, paired);
    if (choice.refusal) |text| {
        why.* = text;
        return error.LongWindowPairUnsupported;
    }
    return choice.settings;
}

/// Capacity and rotary policy of shape `s`: unscaled up to its trained window unless YaRN is always on.
pub fn validateForShape(s: shape_mod.Shape, settings: Settings, paired: bool) !void {
    if (paired and (settings.ssd_experts != null or settings.ple_on_ssd or settings.fsr_trace != null or settings.paged() != null)) return error.FsrNeedsSingleMetalDevice;
    if (settings.horizon) |h| try h.check();
    if (settings.capacity < minimum or settings.capacity > s.maxContext() or settings.capacity % 4 != 0) return error.ContextTooLong;
    if (settings.factor == 0) {
        if (s.yarn_always or settings.capacity > s.trained + 64) return error.BadRotaryPolicy;
    } else if (!s.allowsYarn() or settings.factor != @as(f64, @floatFromInt(s.yarn_factor)) or (settings.capacity <= s.trained and !s.yarn_always)) {
        return error.BadRotaryPolicy;
    }
    if (paired and settings.factor > 0) return error.LongWindowPairUnsupported;
}

/// The load settings for a `--context` window on shape `s`; a window of 0 opens the shape's default capacity.
pub fn planForShape(s: shape_mod.Shape, window: i64, margin: i64, paired: bool) !Choice {
    if (window < 0 or margin < 0) return error.ContextTooLong;
    if (window == 0) return .{ .settings = .{ .capacity = s.default_capacity, .factor = s.rotaryFactor(s.default_capacity) } };
    if (window == s.trained and !s.allowsYarn()) {
        const extra = std.math.cast(usize, margin) orelse return error.ContextTooLong;
        const requested = std.math.add(usize, s.trained, extra) catch return error.ContextTooLong;
        if (requested > s.maxContext()) return error.ContextTooLong;
        const cap = std.mem.alignForward(usize, @max(requested, minimum), 4);
        const settings: Settings = .{ .capacity = cap, .factor = 0 };
        try validateForShape(s, settings, paired);
        return .{ .settings = settings };
    }
    if (window == s.trained) return .{ .settings = .{ .capacity = s.trained, .factor = s.rotaryFactor(s.trained) } };
    if (window > s.trained and !s.allowsYarn()) return error.ContextTooLong;
    if (paired and window > s.trained) return .{ .refusal = "--context past the trained window is served on one Mac; the --speed-up pair reads up to it" };
    const n = std.math.cast(usize, window) orelse return error.ContextTooLong;
    const extra = std.math.cast(usize, margin) orelse return error.ContextTooLong;
    const requested = std.math.add(usize, n, extra) catch return error.ContextTooLong;
    if (requested > s.maxContext()) return error.ContextTooLong;
    const cap = std.mem.alignForward(usize, @max(requested, minimum), 4);
    const settings: Settings = .{ .capacity = cap, .factor = s.rotaryFactor(n) };
    try validateForShape(s, settings, paired);
    return .{ .settings = settings };
}
