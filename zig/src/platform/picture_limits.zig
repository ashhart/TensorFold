//! Thread-scoped decoded image limits shared across every picture module instance in a process.

/// Default per-picture decode ceilings and Pillow's decompression-bomb pixel bound.
pub const default_side: u64 = 8192;
pub const default_pixels: u64 = 16 << 20;
pub const bomb_pixels: u64 = 89478485;

pub const Limits = struct {
    side: u64,
    pixels: u64,
    side_set: bool = false,
    pixels_set: bool = false,

    /// Returns the explicit side limit when set, otherwise `fallback`.
    pub fn resolveSide(l: Limits, fallback: u64) u64 {
        return if (l.side_set) l.side else fallback;
    }

    /// Returns the explicit pixel limit when set, otherwise `fallback`.
    pub fn resolvePixels(l: Limits, fallback: u64) u64 {
        return if (l.pixels_set) l.pixels else fallback;
    }
};

threadlocal var active: ?Limits = null;

pub const Scope = struct {
    previous: ?Limits,

    pub fn deinit(s: Scope) void {
        active = s.previous;
    }
};

/// Installs `limits` on the current thread until `Scope.deinit` restores the previous value.
pub fn enter(limits: Limits) Scope {
    const prev = active;
    active = limits;
    return .{ .previous = prev };
}

/// Active thread-scoped limits, or null when the caller's default limits apply.
pub fn current() ?Limits {
    return active;
}
